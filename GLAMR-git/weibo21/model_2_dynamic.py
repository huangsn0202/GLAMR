# -*- coding: utf-8 -*-
"""两阶段训练接口与逐样本 active-mask Actor-Critic 动态推理。"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Categorical

from model_0_components import (
    CrossModalInteractor,
    GlobalInitializer,
    ImageReader,
    SharedClassifier,
    StateUpdater,
    TextReader,
)
from model_1_policy import PolicyNetwork, ValueNetwork


ACTION_TEXT = 0
ACTION_IMAGE = 1
ACTION_CROSS = 2
ACTION_STOP = 3
NUM_ACTIONS = 4


class DynamicReasoner(nn.Module):
    def __init__(
        self,
        feature_dim: int = 768,
        num_classes: int = 2,
        num_heads: int = 8,
        init_hidden_dim: int = 768,
        policy_hidden_dim: int = 256,
        value_hidden_dim: int = 256,
        dropout: float = 0.1,
        max_steps: int = 4,
        gamma: float = 1.0,
        lambda_cost: float = 0.05,
        lambda_value: float = 0.5,
        lambda_entropy: float = 0.01,
        action_costs: Sequence[float] = (1.0, 1.0, 2.0, 0.0),
    ) -> None:
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError("feature_dim 必须能被 num_heads 整除")
        if max_steps < 1 or len(action_costs) != NUM_ACTIONS:
            raise ValueError("max_steps 必须 >=1 且 action_costs 必须包含四项")
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.max_steps = max_steps
        self.gamma = float(gamma)
        self.lambda_cost = float(lambda_cost)
        self.lambda_value = float(lambda_value)
        self.lambda_entropy = float(lambda_entropy)
        self.register_buffer("action_costs", torch.tensor(action_costs, dtype=torch.float32))

        self.initializer = GlobalInitializer(feature_dim, init_hidden_dim, dropout)
        self.text_reader = TextReader(feature_dim, num_heads, dropout)
        self.image_reader = ImageReader(feature_dim, num_heads, dropout)
        self.cross_interactor = CrossModalInteractor(feature_dim, num_heads, dropout)
        self.state_updater = StateUpdater(feature_dim)
        self.classifier = SharedClassifier(feature_dim, num_classes)

        observation_dim = feature_dim + num_classes + NUM_ACTIONS + 1
        self.policy = PolicyNetwork(observation_dim, policy_hidden_dim, NUM_ACTIONS)
        self.value = ValueNetwork(observation_dim, value_hidden_dim)

    def initial_state(self, batch: dict[str, Tensor]) -> Tensor:
        return self.initializer(batch["text_global"], batch["image_global"])

    def forward_warmup(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        labels = batch["label"].long()
        state_0 = self.initial_state(batch)
        logits_0 = self.classifier(state_0)

        text_content = self.text_reader(state_0, batch["text_local"], batch["text_mask"])
        image_content = self.image_reader(state_0, batch["image_local"])
        cross_content = self.cross_interactor(
            state_0, batch["text_local"], batch["text_mask"], batch["image_local"]
        )

        logits_text = self.classifier(self.state_updater(state_0, text_content))
        logits_image = self.classifier(self.state_updater(state_0, image_content))
        logits_cross = self.classifier(self.state_updater(state_0, cross_content))

        loss_0 = F.cross_entropy(logits_0, labels)
        operation_loss = (
            F.cross_entropy(logits_text, labels)
            + F.cross_entropy(logits_image, labels)
            + F.cross_entropy(logits_cross, labels)
        ) / 3.0
        return {
            "loss": loss_0 + operation_loss,
            "initial_loss": loss_0.detach(),
            "operation_loss": operation_loss.detach(),
            "logits": logits_0,
        }

    def _observation(self, state: Tensor, logits: Tensor, previous_action: Tensor, step: int) -> Tensor:
        probability = torch.softmax(logits, dim=-1)
        ratio = state.new_full((state.shape[0], 1), float(step) / float(self.max_steps))
        return torch.cat((state, probability, previous_action, ratio), dim=-1)

    def _apply_action(
        self,
        action: int,
        batch_indices: Tensor,
        state: Tensor,
        batch: dict[str, Tensor],
        enhanced_text: Tensor | None,
        enhanced_image: Tensor | None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        selected_state = state.index_select(0, batch_indices)
        if action == ACTION_TEXT:
            content = self.text_reader(
                selected_state,
                batch["text_local"].index_select(0, batch_indices),
                batch["text_mask"].index_select(0, batch_indices),
            )
        elif action == ACTION_IMAGE:
            content = self.image_reader(
                selected_state, batch["image_local"].index_select(0, batch_indices)
            )
        elif action == ACTION_CROSS:
            if enhanced_text is None or enhanced_image is None:
                enhanced_text, enhanced_image = self.cross_interactor.enhance(
                    batch["text_local"], batch["text_mask"], batch["image_local"]
                )
            content = self.cross_interactor.read(
                selected_state,
                enhanced_text.index_select(0, batch_indices),
                batch["text_mask"].index_select(0, batch_indices),
                enhanced_image.index_select(0, batch_indices),
            )
        else:
            raise ValueError(f"非停止动作非法：{action}")
        updated = self.state_updater(selected_state, content)
        return state.index_copy(0, batch_indices, updated), enhanced_text, enhanced_image

    def forward_dynamic(
        self,
        batch: dict[str, Tensor],
        *,
        sample_actions: bool,
        compute_rl: bool,
    ) -> dict[str, Tensor]:
        labels = batch.get("label")
        if compute_rl and labels is None:
            raise ValueError("训练强化学习轨迹时必须提供 label")

        state = self.initial_state(batch)
        initial_logits = self.classifier(state)
        batch_size = state.shape[0]
        active = torch.ones(batch_size, dtype=torch.bool, device=state.device)
        previous_action = state.new_zeros((batch_size, NUM_ACTIONS))
        enhanced_text: Tensor | None = None
        enhanced_image: Tensor | None = None
        records: list[dict[str, Tensor]] = []

        for step in range(self.max_steps):
            active_indices = torch.nonzero(active, as_tuple=False).squeeze(1)
            if active_indices.numel() == 0:
                break
            active_state = state.index_select(0, active_indices)
            active_logits = self.classifier(active_state)
            observation = self._observation(
                active_state,
                active_logits,
                previous_action.index_select(0, active_indices),
                step,
            )
            policy_logits = self.policy(observation)
            distribution = Categorical(logits=policy_logits)
            actions = distribution.sample() if sample_actions else torch.argmax(policy_logits, dim=-1)

            rewards = state.new_zeros(active_indices.shape[0])
            if compute_rl:
                active_labels = labels.index_select(0, active_indices).long()  # type: ignore[union-attr]
                loss_before = F.cross_entropy(active_logits, active_labels, reduction="none")

            for action in (ACTION_TEXT, ACTION_IMAGE, ACTION_CROSS):
                positions = torch.nonzero(actions == action, as_tuple=False).squeeze(1)
                if positions.numel() == 0:
                    continue
                selected_indices = active_indices.index_select(0, positions)
                state, enhanced_text, enhanced_image = self._apply_action(
                    action,
                    selected_indices,
                    state,
                    batch,
                    enhanced_text,
                    enhanced_image,
                )
                if compute_rl:
                    logits_after = self.classifier(state.index_select(0, selected_indices))
                    labels_after = labels.index_select(0, selected_indices).long()  # type: ignore[union-attr]
                    loss_after = F.cross_entropy(logits_after, labels_after, reduction="none")
                    improvement = loss_before.index_select(0, positions) - loss_after
                    rewards = rewards.index_copy(
                        0,
                        positions,
                        improvement.detach() - self.lambda_cost * self.action_costs[action],
                    )

            previous_action = previous_action.index_copy(
                0, active_indices, F.one_hot(actions, NUM_ACTIONS).to(state.dtype)
            )
            stopped_indices = active_indices.index_select(
                0, torch.nonzero(actions == ACTION_STOP, as_tuple=False).squeeze(1)
            )
            if stopped_indices.numel() > 0:
                active = active.index_fill(0, stopped_indices, False)

            if compute_rl:
                records.append(
                    {
                        "indices": active_indices,
                        "log_prob": distribution.log_prob(actions),
                        "value": self.value(observation),
                        "entropy": distribution.entropy(),
                        "reward": rewards,
                    }
                )

            if step == self.max_steps - 1:
                active = torch.zeros_like(active)

        final_logits = self.classifier(state)
        result = {"logits": final_logits, "initial_logits": initial_logits}
        if not compute_rl:
            return result

        if not records:
            zero = final_logits.sum() * 0.0
            result.update({"policy_loss": zero, "value_loss": zero, "entropy": zero, "rl_loss": zero})
            return result

        running_return = state.new_zeros(batch_size)
        returns_reversed: list[Tensor] = []
        for record in reversed(records):
            indices = record["indices"]
            current_return = record["reward"] + self.gamma * running_return.index_select(0, indices)
            running_return = running_return.index_copy(0, indices, current_return)
            returns_reversed.append(current_return)
        returns = list(reversed(returns_reversed))

        all_log_prob = torch.cat([record["log_prob"] for record in records])
        all_value = torch.cat([record["value"] for record in records])
        all_entropy = torch.cat([record["entropy"] for record in records])
        all_return = torch.cat(returns)
        advantage = all_return - all_value
        policy_loss = -(all_log_prob * advantage.detach()).mean()
        value_loss = F.mse_loss(all_value, all_return.detach())
        entropy = all_entropy.mean()
        rl_loss = policy_loss + self.lambda_value * value_loss - self.lambda_entropy * entropy
        result.update(
            {
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
                "rl_loss": rl_loss,
            }
        )
        return result

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        return self.forward_dynamic(batch, sample_actions=False, compute_rl=False)["logits"]


import torch
from torch import nn
from torch.utils.data import DataLoader

from data_train.dataset import OsuDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    def __init__(self, obs_dim, lr=1e-4) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 4),
        )
        self.to(DEVICE)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.move_loss = nn.SmoothL1Loss()
        self.click_loss = nn.BCEWithLogitsLoss()
        self.total_loss = float("inf")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def save_weight(self, dest: str) -> None:
        torch.save(self.state_dict(), dest)

    def model_train(
        self, train_epochs: int, train_loader: DataLoader, dest: str
    ) -> None:

        train_count = 1

        for epoch in range(train_epochs):
            for _, x, y in train_loader:
                y_hat = self.forward(x)

                pred_move = y_hat[..., :2]
                true_move = y[..., :2]
                move_loss = self.move_loss(pred_move, true_move)

                pred_click = y_hat[..., 2:]
                true_click = y[..., 2:]
                click_loss = self.click_loss(pred_click, true_click)

                self.optim.zero_grad()
                total_loss = move_loss + click_loss * 2.0
                total_loss.backward()
                self.optim.step()

                train_count += 1

                if train_count % 100 == 0:
                    print(
                        f"Epoch: {train_count}, Move Loss: {move_loss.item():.6f}, Click Loss: {click_loss.item():.6f}"
                    )
                    self.save_weight(dest)
                    current_loss = move_loss.item() ** 2 + click_loss.item() ** 2
                    if current_loss < self.total_loss:
                        self.total_loss = current_loss
                        self.save_weight("best_" + dest)
                        print("Best")
                    print(f"Pred Move: {pred_move[10, ...]}")
                    print(f"True Move: {true_move[10, ...]}")
                    print(f"Pred Click: {pred_click[10, ...]}")
                    print(f"True Click: {true_click[10, ...]}")
                    print()

        print(
            f"y_hat: {y_hat.shape}",
            f"y: {y.shape}",
            f"pred: {pred_click.shape}",
            f"true: {true_click.shape}",
        )
        print(
            f"Epoch: {epoch}, Move Loss: {move_loss.item():.4f}, Click Loss: {click_loss.item():.4f}"
        )

    def train_with_model_prediction(
        self, train_epochs: int, train_loader: DataLoader[OsuDataset], dest: str
    ) -> None:
        self.train()
        train_count = 0

        for epoch in range(train_epochs):
            # First 30 epochs train with model prediction by a probability of 0.5
            # Then increase the probability to 0.8
            use_model_prob = 1.0 # min(0.8, max((epoch - 20) / 20, 0.5))
            for frame, x, y in train_loader:
                batch_size = x.shape[0]
                use_model = torch.rand((batch_size, 4), device=DEVICE) < use_model_prob
                obs = self.fill_last_5_frame_obs(frame, use_model)

                y_hat = self.forward(obs)

                pred_move = y_hat[..., :2]
                true_move = y[..., :2]
                move_loss = self.move_loss(pred_move, true_move)

                pred_click = y_hat[..., 2:]
                true_click = y[..., 2:]
                click_loss = self.click_loss(pred_click, true_click)

                self.optim.zero_grad()
                total_loss = move_loss + click_loss * 2.0
                total_loss.backward()
                self.optim.step()

                train_count += 1


            current_loss = total_loss.item()
            self.save_weight(dest)
            if current_loss < self.total_loss:
                self.total_loss = current_loss
                self.save_weight("best_" + dest)
                print("Best")
            print(
                f"Epoch: {epoch}, Batch: {train_count}, "
                f"Move Loss: {move_loss.item():.6f}, "
                f"Click Loss: {click_loss.item():.6f}"
            )

        print(f"Move Loss: {move_loss.item():.4f}, Click Loss: {click_loss.item():.4f}")

    def inference(self, pred: torch.Tensor) -> torch.Tensor:
        out = self.forward(pred)
        # Cursor position
        torch.clamp(out[..., :2], -1.0, 1.0, out=out[..., :2])
        # Button press
        out[..., 2:] = (out[..., 2:] > 0).to(dtype=out.dtype)
        return out

    def test(self, test_epochs, test_loader) -> None:
        self.eval()
        with torch.no_grad():
            for _ in range(test_epochs):
                for _, x, y in test_loader:
                    y_hat = self.forward(x)

                    pred_move = y_hat[..., :2]
                    true_move = y[..., :2]

                    pred_click = y_hat[..., 2:]
                    true_click = y[..., 2:]
                    if not true_click[10, ...].any():
                        continue
                    print(f"Pred Move: {pred_move[10, ...]}")
                    print(f"True Move: {true_move[10, ...]}")
                    print(f"Move loss: {self.move_loss(pred_move, true_move).item():.6f}")
                    # print(f"First Slider: {x[10][2:4]}")
                    # print(f"First Object: {x[10][18:20]}")
                    # print(f"Time To Hit: {x[10][23]}")
                    print(f"Pred Click: {pred_click[10, ...]}")
                    print(f"True Click: {true_click[10, ...]}")
                    print(
                        f"Click loss: {self.click_loss(pred_click, true_click).item():.6f}"
                    )
                    print()

    def fill_last_5_frame_obs(
        self,
        frame_batch: torch.Tensor,
        use_model: torch.Tensor,
    ) -> torch.Tensor:
        dataset = OsuDataset()
        frame_batch_int: list[int] = frame_batch.flatten().int().tolist()
        batch_size = len(frame_batch_int)

        corrected_obs = torch.empty((batch_size, 105), device=DEVICE)
        corrected_actions = torch.empty((batch_size, 20), device=DEVICE)

        for batch_index, frame in enumerate(frame_batch_int):
            _, first_obs, _ = dataset[max(0, frame - 4)]
            action_history = first_obs[105:125].clone()
            simulated_actions: list[torch.Tensor] = [action_history[-4:].clone()]
            current_obs = first_obs[:105].clone()

            for step in range(4):
                current_frame = max(0, frame - 4 + step)
                _, current_data, _ = dataset[current_frame]
                _, next_data, _ = dataset[max(0, current_frame + 1)]
                recorded_previous_action = current_data[105:125][-4:].clone()
                next_action = next_data[105:125][-4:].clone()

                if use_model[batch_index, step].item():
                    model_input = torch.cat((current_obs, action_history))
                    model_action = self.forward(model_input)

                    rollout_action = model_action.detach().clone()
                    rollout_action[:2].clamp_(-1.0, 1.0)
                    rollout_action[2:] = ((rollout_action[2:]) >= 0).to(dtype=torch.float32)

                    selected_action = rollout_action

                    next_obs = self.processed_obs_with_model_pred(
                        next_data[:105].clone(),
                        simulated_actions[-1],
                        recorded_previous_action,
                        next_action,
                        selected_action,
                    )

                else:
                    selected_action = next_action
                    next_obs = next_data[:105].clone()

                action_history = torch.cat((action_history[4:], next_action))
                action_history[-4:] = selected_action
                simulated_actions.append(selected_action)
                current_obs = next_obs

            corrected_obs[batch_index] = current_obs
            corrected_actions[batch_index] = action_history

        return torch.cat((corrected_obs, corrected_actions), dim=-1)

    def processed_obs_with_model_pred(
        self,
        obs: torch.Tensor,
        previous_action: torch.Tensor,
        recorded_previous_action: torch.Tensor,
        current_action: torch.Tensor,
        model_action: torch.Tensor,
    ) -> torch.Tensor:
        """the relative position of the hit circle and slider need to be re-calculated if the model predicts the action"""
        recorded_displacement = current_action[:2] - recorded_previous_action[:2]
        velocity = obs[:2]
        valid_velocity = velocity.abs() > 1e-6
        dt_values = torch.where(
            valid_velocity,
            recorded_displacement / velocity,
            torch.ones_like(velocity),
        )
        dt = dt_values.mean()
        if abs(dt.item()) < 1e-6:
            dt = torch.ones((), device=obs.device)

        obs[:2] = (model_action[:2] - previous_action[:2]) / dt

        obs[4:6] = obs[2:4] - model_action[:2]  # Slider ball distance to cursor
        obs[6] = torch.norm(obs[4:6])  # Scalar distance to the cursor

        # slider scalar distance is calculated later
        for i in range(10):
            base = 14 + 9 * i
            obj_pos = obs[base + 3 : base + 5]
            obj_delta = obj_pos - model_action[:2]
            obs[base + 5 : base + 7] = obj_delta
            obs[base + 7] = torch.norm(obj_delta)

        return obs

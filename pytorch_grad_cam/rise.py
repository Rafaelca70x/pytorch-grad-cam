import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from pytorch_grad_cam.base_cam import BaseCAM
from pytorch_grad_cam.utils.image import scale_cam_image

# Based on:
# https://arxiv.org/pdf/1806.07421
# https://github.com/eclique/RISE/tree/master
# Vitali Petsiuk, Abir Das, Kate Saenko
# RISE: Randomized Input Sampling for Explanation of Black-box Models


class RISE(BaseCAM):
    def __init__(
        self,
        model,
        target_layers,
        reshape_transform=None,
        batch_size=32,
    ):
        super(RISE, self).__init__(
            model,
            target_layers,
            reshape_transform=reshape_transform,
            uses_gradients=False,
        )
        self.activations_and_grads.release()
        self.activations_and_grads = None
        self.batch_size = batch_size
        self.masks = None
        self.N = 0
        self.p1 = 0.5

    def generate_masks(self, N, s, p1, input_size, savepath="masks.npy"):
        cell_size = np.ceil(np.array(input_size) / s).astype(int)
        up_size = (int((s + 1) * cell_size[0]), int((s + 1) * cell_size[1]))

        grid = (np.random.rand(N, s, s) < p1).astype("float32")
        grid_tensor = torch.from_numpy(grid).unsqueeze(1)  # (N, 1, s, s)
        upsampled = F.interpolate(
            grid_tensor, size=up_size, mode="bilinear", align_corners=False
        ).squeeze(1).numpy()  # (N, H, W)

        masks = np.empty((N, *input_size))
        for i in tqdm(range(N), desc="Generating masks"):
            x = np.random.randint(0, cell_size[0])
            y = np.random.randint(0, cell_size[1])
            masks[i] = upsampled[i][x: x + input_size[0], y: y + input_size[1]]

        masks = masks.reshape(-1, 1, *input_size)
        np.save(savepath, masks)

        self.masks = torch.from_numpy(masks).float().to(self.device)
        self.N = N
        self.p1 = p1

    def load_masks(self, filepath, p1=0.5):
        self.masks = torch.from_numpy(
            np.load(filepath)
        ).float().to(self.device)
        self.N = self.masks.shape[0]
        self.p1 = p1

    def get_cam_weights(self, input_tensor, target_layer, targets, activations, grads):
        raise NotImplementedError(
            "RISE overrides forward() directly and does not use get_cam_weights."
        )

    def forward(self, input_tensor, targets=None, eigen_smooth=False):
        input_tensor = input_tensor.to(self.device)
        B, C, H, W = input_tensor.size()

        if self.masks is None:
            self.generate_masks(N=1000, s=8, p1=0.5, input_size=(H, W))

        with torch.no_grad():
            stack = torch.mul(
                self.masks.view(self.N, 1, H, W),
                input_tensor.data.view(B * C, H, W)
            ).view(B * self.N, C, H, W)

            p = []
            for i in tqdm(range(0, self.N * B, self.batch_size)):
                batch = stack[i: i + self.batch_size]
                p.append(self.model(batch))
            p = torch.cat(p)

            CL = p.size(1)
            p = p.view(self.N, B, CL)

            sal = torch.matmul(
                p.permute(1, 2, 0),
                self.masks.view(self.N, H * W)
            ).view(B, CL, H, W) / self.N / self.p1

            if targets is None:
                _, target_indices = torch.max(p.sum(0), dim=1)
            else:
                target_indices = torch.tensor(
                    [t.category for t in targets], device=self.device
                )

        sal = sal[range(B), target_indices]
        result = np.maximum(sal.cpu().numpy(), 0)
        return scale_cam_image(result)

    def __del__(self):
        pass

    def __exit__(self, exc_type, exc_value, exc_tb):
        if isinstance(exc_value, IndexError):
            print(
                f"An exception occurred in CAM with block: {exc_type}. "
                f"Message: {exc_value}"
            )
            return True
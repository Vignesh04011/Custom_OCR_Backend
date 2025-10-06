import torch
import torch.nn as nn

class CRNN(nn.Module):
    """
    CRNN (Convolutional Recurrent Neural Network)
    for handwritten text recognition.

    Input:  [B, 1, H, W]  grayscale image (height ~32)
    Output: [T, B, C]  sequence of logits (for CTC decoding)
    """
    def __init__(self, imgH=32, nc=1, nclass=80, nh=256):
        super(CRNN, self).__init__()
        assert imgH % 16 == 0, "imgH must be multiple of 16"

        # CNN feature extractor
        self.cnn = nn.Sequential(
            nn.Conv2d(nc, 64, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # 64x(H/2)x(W/2)

            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # 128x(H/4)x(W/4)

            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),  # 256x(H/8)x(W/4)

            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),  # 512x(H/16)x(W/4)

            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(True)  # 512x(H/16-1)x(W/4-1)
        )

        # Two LSTM layers for sequential modeling
        self.rnn1 = nn.LSTM(512, nh, bidirectional=True, batch_first=False)
        self.rnn2 = nn.LSTM(nh * 2, nh, bidirectional=True, batch_first=False)

        # Fully-connected output layer to character classes
        self.fc = nn.Linear(nh * 2, nclass)

    def forward(self, x):
        """
        x: [B, 1, H, W]
        return: [T, B, C]
        """
        conv = self.cnn(x)  # [B, C, H', W']
        b, c, h, w = conv.size()
        assert h == 1, f"Expected height=1 after CNN, got {h}"
        conv = conv.squeeze(2)              # [B, C, W]
        conv = conv.permute(2, 0, 1)        # [W, B, C]

        # Recurrent layers
        out, _ = self.rnn1(conv)
        out, _ = self.rnn2(out)

        # Final linear layer
        T, B, H = out.size()
        out = self.fc(out.view(T * B, H))
        out = out.view(T, B, -1)
        return out


# Optional test snippet
if __name__ == "__main__":
    model = CRNN(imgH=32, nc=1, nclass=80)
    dummy = torch.randn(2, 1, 32, 128)
    out = model(dummy)
    print("Output shape:", out.shape)  # Expect [T, B, C]

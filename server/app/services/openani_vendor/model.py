"""OpenANI generator: motion autoencoder, body flow model, face flow model. All start from random weights.

One generation step makes WINDOW new frames from HISTORY frames that were really shown, the speech
around the window, the turn state and optional gesture/contact conditions.
"""
import math

import torch
from torch import nn

from . import features, garment as cloth

WINDOW = 12          # new frames per step (0.4 s)
HISTORY = 4          # frames of shown pose the step continues from
LATENT_TOKENS = 6    # latent tokens per window
LATENT_DIM = 32
MEL_BINS = 80
MEL_FRAMES = 72      # 1.2 s of speech at 60 mel frames/s: 0.47 s before, the 0.4 s window, 0.33 s ahead
AUDIO_TOKENS = 18
FACE_DIM = 52

# Turn state: what the speaker is doing during this window.
SPEAKING, PAUSE, TAIL, LISTENING = range(4)
TURN_STATES = 4


class Block(nn.Module):
    def __init__(self, width, heads, context=False, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross = context
        if context:
            self.norm2 = nn.LayerNorm(width)
            self.context = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 3), nn.GELU(), nn.Linear(width * 3, width))

    def forward(self, x, context=None):
        y = self.norm1(x)
        x = x + self.attention(y, y, y, need_weights=False)[0]
        if self.cross:
            x = x + self.context(self.norm2(x), context, context, need_weights=False)[0]
        return x + self.mlp(self.norm3(x))


def time_embedding(t, width):
    half = width // 2
    scale = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    angle = t[:, None] * 1000 * scale
    return torch.cat((angle.sin(), angle.cos()), -1)


class MotionAutoencoder(nn.Module):
    """WINDOW feature frames <-> LATENT_TOKENS x LATENT_DIM, both sides see the HISTORY frames."""

    def __init__(self, width=256, layers=4, heads=4):
        super().__init__()
        self.frame = nn.Linear(features.DIM, width)
        self.position = nn.Parameter(torch.randn(HISTORY + WINDOW, width) * 0.02)
        self.queries = nn.Parameter(torch.randn(LATENT_TOKENS, width) * 0.02)
        self.encoder = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.to_latent = nn.Linear(width, LATENT_DIM * 2)
        self.from_latent = nn.Linear(LATENT_DIM, width)
        self.outputs = nn.Parameter(torch.randn(WINDOW, width) * 0.02)
        self.decoder = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.head = nn.Linear(width, features.DIM)

    def encode(self, history, window, sample=True):
        frames = self.frame(torch.cat((history, window), 1)) + self.position
        x = torch.cat((self.queries.expand(len(frames), -1, -1), frames), 1)
        for block in self.encoder:
            x = block(x)
        mean, log_variance = self.to_latent(x[:, :LATENT_TOKENS]).chunk(2, -1)
        latent = mean + torch.randn_like(mean) * (0.5 * log_variance).exp() if sample else mean
        return latent, mean, log_variance

    def decode(self, history, latent):
        past = self.frame(history) + self.position[:HISTORY]
        x = torch.cat((self.from_latent(latent), past, self.outputs.expand(len(latent), -1, -1)), 1)
        for block in self.decoder:
            x = block(x)
        # The network predicts the change from the last shown frame, so a window always starts where history ended.
        return history[:, -1:] + self.head(x[:, -WINDOW:])


class AudioEncoder(nn.Module):
    """Normalised log-mel [B, MEL_BINS, MEL_FRAMES] -> AUDIO_TOKENS tokens."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(MEL_BINS, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.GELU())
        self.position = nn.Parameter(torch.randn(AUDIO_TOKENS, width) * 0.02)

    def forward(self, mel):
        return self.net(mel).transpose(1, 2) + self.position


class Condition(nn.Module):
    """Everything the generator is told besides the pose history and the sound."""

    def __init__(self, width, styles, gestures):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.turn = nn.Embedding(TURN_STATES, width)
        self.remaining = nn.Linear(2, width)        # seconds to the end of the turn (clipped), and whether it is known
        self.style = nn.Embedding(styles, width)
        self.gesture = nn.Embedding(gestures + 1, width, padding_idx=0)  # 0 = no gesture
        self.cue = nn.Linear(2, width)              # seconds since the gesture began and until it ends, both / 4
        self.anchor = nn.Linear(4, width)           # heading and place relative to where the session began
        self.garment = nn.Linear(cloth.WIDTH, width)  # the profile of the worn skirt (openani/garment.py)
        nn.init.zeros_(self.garment.weight), nn.init.zeros_(self.garment.bias)  # absent until it is trained
        self.command = nn.Linear(5, width)          # the way to the place she should keep (openani/data.py)
        # No command is all zeros and has no effect; a given one must be heard from the first training step. Started
        # from zero weights it stayed faint for 25 000 steps (runs/g5/body-weak-command) and she ignored it.
        nn.init.normal_(self.command.weight, std=0.3), nn.init.zeros_(self.command.bias)
        self.width = width

    def forward(self, t, turn, remaining, style, gesture, cue, anchor=None, garment=None, command=None):
        place = self.turn(turn) + self.remaining(remaining)
        if anchor is not None:
            place = place + self.anchor(anchor)
        if garment is not None:
            place = place + self.garment(garment)
        if command is not None:
            place = place + self.command(command)
        tokens = [self.time(time_embedding(t, self.width)), place,
                  self.style(style), self.gesture(gesture) + self.cue(cue) * (gesture > 0)[:, None]]
        return torch.stack(tokens, 1)


class FlowModel(nn.Module):
    """Predicts the flow velocity of a noisy window given history, speech and the condition tokens.

    `shape` is (tokens, dim) of the generated tensor: latent tokens for the body, frames for the face.
    `target`/`target_mask` pin part of the window to a stored exemplar (a bank gesture or a contact pose);
    the model fills in the approach and the exit.
    """

    def __init__(self, shape, history_dim, width=256, layers=8, heads=4, styles=16, gestures=64, direct=False):
        super().__init__()
        self.tokens, self.dim = shape
        # A gesture command is rare in the data; added straight to the generated tokens it cannot be overlooked.
        self.direct = direct
        self.inputs = nn.Linear(self.dim * 2 + 1, width)
        self.position = nn.Parameter(torch.randn(self.tokens, width) * 0.02)
        self.history = nn.Linear(history_dim, width)
        self.history_position = nn.Parameter(torch.randn(HISTORY, width) * 0.02)
        self.audio = AudioEncoder(width)
        self.condition = Condition(width, styles, gestures)
        self.blocks = nn.ModuleList(Block(width, heads, context=True) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, self.dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, t, history, mel, turn, remaining, style, gesture, cue, anchor=None, target=None, target_mask=None,
                garment=None, command=None):
        if target is None or target_mask is None:
            target = torch.zeros_like(x)
            target_mask = torch.zeros_like(x[..., :1])
        tokens = self.inputs(torch.cat((x, target * target_mask, target_mask), -1)) + self.position
        if self.direct:
            order = self.condition.gesture(gesture) + self.condition.cue(cue) * (gesture > 0)[:, None]
            tokens = tokens + order[:, None]
        if command is not None:
            # A root command changes the whole window (she steps or turns), so it also goes straight to the generated tokens.
            tokens = tokens + self.condition.command(command)[:, None]
        context = torch.cat((self.history(history) + self.history_position, self.audio(mel),
                             self.condition(t, turn, remaining, style, gesture, cue, anchor, garment, command)), 1)
        for block in self.blocks:
            tokens = block(tokens, context)
        return self.head(self.norm(tokens))

    @torch.no_grad()
    def sample(self, history, mel, turn, remaining, style, gesture, cue, anchor=None, steps=4, guidance=1.0,
               target=None, target_mask=None, noise=None, style_guidance=1.0, null_style=None, garment=None, command=None,
               command_guidance=1.0):
        """Euler integration from noise (t=0) to the window (t=1).

        `style_guidance` > 1 pushes away from the answer for an unnamed style (`null_style`), so the manner of
        the requested style comes out stronger; it costs a second network call per step.
        `command_guidance` > 1 does the same for a root command against no command: she follows it more firmly."""
        x = torch.randn(len(history), self.tokens, self.dim, device=history.device) if noise is None else noise
        for index in range(steps):
            t = torch.full((len(x),), index / steps, device=x.device)
            velocity = self(x, t, history, mel, turn, remaining, style, gesture, cue, anchor, target, target_mask, garment, command)
            if guidance != 1.0:
                # Guidance pushes away from the answer that ignores the speech and the gesture command.
                free = self(x, t, history, torch.zeros_like(mel), turn, remaining, style, torch.zeros_like(gesture),
                            torch.zeros_like(cue), anchor, target, target_mask, garment, command)
                velocity = free + guidance * (velocity - free)
            if style_guidance != 1.0 and null_style is not None:
                plain = self(x, t, history, mel, turn, remaining, torch.full_like(style, null_style), gesture, cue, anchor,
                             target, target_mask, garment, command)
                velocity = plain + style_guidance * (velocity - plain)
            if command_guidance != 1.0 and command is not None and bool(command.abs().sum() > 0):
                idle = self(x, t, history, mel, turn, remaining, style, gesture, cue, anchor, target, target_mask, garment,
                            torch.zeros_like(command))
                velocity = idle + command_guidance * (velocity - idle)
            x = x + velocity / steps
        return x


def body_flow(**options):
    return FlowModel((LATENT_TOKENS, LATENT_DIM), features.DIM, **options)


def face_flow(**options):
    options.setdefault("layers", 5)
    return FlowModel((WINDOW, FACE_DIM), FACE_DIM, **options)


def parameters(module):
    return sum(p.numel() for p in module.parameters())

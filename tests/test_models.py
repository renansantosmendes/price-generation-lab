import torch

from quantgan.models import Discriminator, Generator


def test_generator_sample_noise_shape():
    gen = Generator(noise_dim=3, hidden_channels=4, num_layers=2)

    noise = gen.sample_noise(batch_size=5, seq_len=16, device=torch.device("cpu"))

    assert noise.shape == (5, 16, 3)


def test_generator_forward_shape():
    gen = Generator(noise_dim=3, hidden_channels=4, num_layers=2)
    noise = torch.randn(5, 16, 3)

    out = gen(noise)

    assert out.shape == (5, 16, 1)


def test_discriminator_forward_shape():
    disc = Discriminator(hidden_channels=4, num_layers=2)
    x = torch.randn(5, 16, 1)

    scores = disc(x)

    assert scores.shape == (5,)


def test_generator_output_feeds_discriminator_end_to_end():
    gen = Generator(noise_dim=3, hidden_channels=4, num_layers=2)
    disc = Discriminator(hidden_channels=4, num_layers=2)

    noise = gen.sample_noise(batch_size=2, seq_len=16, device=torch.device("cpu"))
    fake = gen(noise)
    scores = disc(fake)

    assert scores.shape == (2,)

import torch

from quantgan.tcn import Chomp1d, TemporalBlock, TemporalConvNet


def test_chomp1d_removes_trailing_elements():
    chomp = Chomp1d(chomp_size=3)
    x = torch.randn(2, 4, 10)

    out = chomp(x)

    assert out.shape == (2, 4, 7)


def test_chomp1d_is_noop_when_chomp_size_is_zero():
    chomp = Chomp1d(chomp_size=0)
    x = torch.randn(2, 4, 10)

    out = chomp(x)

    assert out.shape == x.shape
    torch.testing.assert_close(out, x)


def test_temporal_block_preserves_sequence_length_and_changes_channels():
    block = TemporalBlock(n_inputs=3, n_outputs=8, kernel_size=4, dilation=2)
    x = torch.randn(5, 3, 20)

    out = block(x)

    assert out.shape == (5, 8, 20)


def test_temporal_conv_net_output_shape_matches_last_channel_count():
    net = TemporalConvNet(num_inputs=2, num_channels=[4, 4, 1], kernel_size=3)
    x = torch.randn(3, 2, 16)

    out = net(x)

    assert out.shape == (3, 1, 16)

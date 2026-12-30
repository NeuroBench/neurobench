from neurobench.models.torch_model import TorchModel
from neurobench.models.snntorch_models import SNNTorchModel
from neurobench.metrics.workload import ActivationSparsity

import unittest
import torch
import torch.nn as nn

from .models.model_list import SimpleCustomSNN, SimpleStepSNN, simple_RNN, simple_GRU

try:
    import norse.torch as norse
except ImportError:
    norse = None
else:
    from neurobench.models.norse_model import NorseModel


def zero_fraction(tensor):
    """Count the zeros directly, as reference value for the activation sparsity."""
    return (tensor == 0).sum().item() / tensor.numel()


def run_activation_sparsity(model, data):
    """Run the model with hooks and return its output and activation sparsity."""
    model.register_hooks()
    with torch.no_grad():
        output = model(data)
    sparsity = ActivationSparsity()(model, output, None)
    model.cleanup_hooks()
    return output, sparsity


class TestSNNTorchModel(unittest.TestCase):
    """Tests SNNTorchModel class."""

    def setUp(self):
        """Set up test networks and models."""
        self.custom_net = SimpleCustomSNN()
        self.custom_model = SNNTorchModel(self.custom_net, custom_forward=True)

        self.step_net = SimpleStepSNN()
        self.step_model = SNNTorchModel(self.step_net, custom_forward=False)

    def test_custom_forward_runs(self):
        """Test that custom_forward=True calls net.forward directly without error."""
        # (batch, timesteps, channels=5, length=5) for Conv1d(5, 1, 5)
        batch = torch.randn(1, 50, 5, 5)
        output = self.custom_model(batch)
        self.assertIsInstance(output, torch.Tensor)

    def test_custom_forward_output_shape(self):
        """Test that custom_forward=True returns correct shape (batch, timesteps,
        ...)."""
        batch = torch.randn(1, 50, 5, 5)
        output = self.custom_model(batch)
        # conv1d(5,1,5) on length=5 -> length=1, so output is (batch, timesteps, 1, 1)
        self.assertEqual(output.shape[0], 1)  # batch
        self.assertEqual(output.shape[1], 50)  # timesteps

    def test_step_forward_runs(self):
        """Test that custom_forward=False runs step-by-step without error."""
        # (batch, timesteps, features=10)
        batch = torch.randn(2, 30, 10)
        output = self.step_model(batch)
        self.assertIsInstance(output, torch.Tensor)

    def test_step_forward_output_shape(self):
        """Test that custom_forward=False stacks spikes to (batch, timesteps,
        features)."""
        batch = torch.randn(2, 30, 10)
        output = self.step_model(batch)
        self.assertEqual(output.shape, (2, 30, 5))  # (batch, timesteps, out_features)

    def test_step_forward_output_is_spikes(self):
        """Test that non-custom forward output contains only spike values (0 or 1)."""
        batch = torch.randn(2, 30, 10)
        output = self.step_model(batch)
        unique_values = output.unique()
        for v in unique_values:
            self.assertIn(v.item(), [0.0, 1.0])

    def test_net_is_in_eval_mode(self):
        """Test that the wrapped network is set to eval mode on init."""
        self.assertFalse(self.custom_net.training)
        self.assertFalse(self.step_net.training)

    def test_net_returns_underlying_network(self):
        """Test that __net__ returns the original network."""
        self.assertIs(self.custom_model.__net__(), self.custom_net)
        self.assertIs(self.step_model.__net__(), self.step_net)

    def test_step_forward_resets_state_between_calls(self):
        """Test that two identical inputs produce identical outputs (state is reset)."""
        batch = torch.randn(2, 30, 10)
        output1 = self.step_model(batch)
        output2 = self.step_model(batch)
        self.assertTrue(torch.equal(output1, output2))

    def test_custom_forward_batch_size(self):
        """Test that custom_forward respects different batch sizes."""
        for batch_size in [1, 4, 8]:
            batch = torch.randn(batch_size, 50, 5, 5)
            output = self.custom_model(batch)
            self.assertEqual(output.shape[0], batch_size)


class TestTorchModel(unittest.TestCase):
    """Tests TorchModel class."""

    def setUp(self):
        """Set up test networks and models."""
        self.rnn_net = simple_RNN()
        self.rnn_model = TorchModel(self.rnn_net)

        self.gru_net = simple_GRU()
        self.gru_model = TorchModel(self.gru_net)

        # (batch, features)
        self.x = torch.randn(4, 25)
        # (batch, hidden_size)
        self.hidden = torch.zeros(4, 5)

    def test_rnn_forward_runs(self):
        """Test that the RNN model runs without error."""
        output = self.rnn_model((self.x, self.hidden))
        self.assertIsInstance(output, torch.Tensor)

    def test_rnn_forward_output_shape(self):
        """Test that the RNN model returns the correct output shape."""
        output = self.rnn_model((self.x, self.hidden))
        self.assertEqual(output.shape, (4, 5))

    def test_gru_forward_runs(self):
        """Test that the GRU model runs without error."""
        output = self.gru_model((self.x, self.hidden))
        self.assertIsInstance(output, torch.Tensor)

    def test_gru_forward_output_shape(self):
        """Test that the GRU model returns the correct output shape."""
        output = self.gru_model((self.x, self.hidden))
        self.assertEqual(output.shape, (4, 5))

    def test_rnn_output_is_non_negative(self):
        """Test that ReLU is applied and output contains no negative values."""
        output = self.rnn_model((self.x, self.hidden))
        self.assertTrue((output >= 0).all())

    def test_gru_output_is_non_negative(self):
        """Test that ReLU is applied and output contains no negative values."""
        output = self.gru_model((self.x, self.hidden))
        self.assertTrue((output >= 0).all())

    def test_rnn_net_is_in_eval_mode(self):
        """Test that the wrapped RNN network is set to eval mode on init."""
        self.assertFalse(self.rnn_net.training)

    def test_gru_net_is_in_eval_mode(self):
        """Test that the wrapped GRU network is set to eval mode on init."""
        self.assertFalse(self.gru_net.training)

    def test_rnn_net_returns_underlying_network(self):
        """Test that __net__ returns the original RNN network."""
        self.assertIs(self.rnn_model.__net__(), self.rnn_net)

    def test_gru_net_returns_underlying_network(self):
        """Test that __net__ returns the original GRU network."""
        self.assertIs(self.gru_model.__net__(), self.gru_net)

    def test_rnn_forward_is_deterministic(self):
        """Test that two identical inputs produce identical outputs for RNN."""
        output1 = self.rnn_model((self.x, self.hidden))
        output2 = self.rnn_model((self.x, self.hidden))
        self.assertTrue(torch.equal(output1, output2))

    def test_gru_forward_is_deterministic(self):
        """Test that two identical inputs produce identical outputs for GRU."""
        output1 = self.gru_model((self.x, self.hidden))
        output2 = self.gru_model((self.x, self.hidden))
        self.assertTrue(torch.equal(output1, output2))

    def test_rnn_different_batch_sizes(self):
        """Test that the RNN model handles different batch sizes correctly."""
        for batch_size in [1, 4, 8]:
            x = torch.randn(batch_size, 25)
            hidden = torch.zeros(batch_size, 5)
            output = self.rnn_model((x, hidden))
            self.assertEqual(output.shape, (batch_size, 5))

    def test_gru_different_batch_sizes(self):
        """Test that the GRU model handles different batch sizes correctly."""
        for batch_size in [1, 4, 8]:
            x = torch.randn(batch_size, 25)
            hidden = torch.zeros(batch_size, 5)
            output = self.gru_model((x, hidden))
            self.assertEqual(output.shape, (batch_size, 5))


class TupleReLU(nn.Module):
    """Activation layer that returns a tuple (activations, state)."""

    def forward(self, x):
        return torch.relu(x), x


class TestActivationOutputs(unittest.TestCase):
    """Tests the activation sparsity of layers with tensor and tuple outputs."""

    def setUp(self):
        """Set up test data."""
        torch.manual_seed(0)
        self.x = torch.randn(4, 6)

    def test_tensor_output(self):
        """Test that the output of a layer returning a tensor is used unchanged."""
        model = TorchModel(nn.Sequential(nn.Linear(6, 12), nn.ReLU()))
        output, sparsity = run_activation_sparsity(model, self.x)
        self.assertGreater(sparsity, 0.0)
        self.assertAlmostEqual(sparsity, zero_fraction(output))

    def test_tuple_output(self):
        """Test that only the first element of a tuple output is used."""
        model = TorchModel(nn.Sequential(nn.Linear(6, 12), TupleReLU()))
        model.add_activation_module(TupleReLU)
        output, sparsity = run_activation_sparsity(model, self.x)
        self.assertGreater(sparsity, 0.0)
        self.assertAlmostEqual(sparsity, zero_fraction(output[0]))


class CellSNN(nn.Module):
    """Network that runs a Norse cell over batch first data and returns its spikes."""

    def __init__(self, cell):
        super().__init__()
        self.fc = nn.Linear(6, 12, bias=False)
        self.cell = cell

    def forward(self, x):
        state = None
        spikes = []
        for step in range(x.shape[1]):
            z, state = self.cell(self.fc(x[:, step]), state)
            spikes.append(z)
        return torch.stack(spikes, dim=1)


@unittest.skipIf(norse is None, "Norse is not installed")
class TestNorseModel(unittest.TestCase):
    """Tests NorseModel class."""

    def setUp(self):
        """Set up test data."""
        torch.manual_seed(0)
        # (batch, timesteps, features), scaled up to make the neurons spike
        self.x = 20 * torch.rand(4, 30, 6)

    def test_sparsity_equals_spike_count(self):
        """Test that the sparsity equals a direct spike count, also for recurrent
        cells."""
        for cell in (norse.LIFCell(), norse.LIFRecurrentCell(12, 12)):
            with self.subTest(cell=type(cell).__name__):
                spikes, sparsity = run_activation_sparsity(
                    NorseModel(CellSNN(cell)), self.x
                )
                self.assertGreater(spikes.sum().item(), 0)
                self.assertAlmostEqual(sparsity, zero_fraction(spikes))

    def test_zero_input_gives_full_sparsity(self):
        """Test that a network without spikes has an activation sparsity of 1."""
        model = NorseModel(CellSNN(norse.LIFCell()))
        _, sparsity = run_activation_sparsity(model, torch.zeros_like(self.x))
        self.assertEqual(sparsity, 1.0)

    def test_sequential_state(self):
        """Test that only the spikes of a SequentialState network are returned."""
        net = norse.SequentialState(nn.Linear(6, 12), norse.LIF())
        # Norse layers expect time first
        spikes, sparsity = run_activation_sparsity(
            NorseModel(net), self.x.transpose(0, 1)
        )
        self.assertIsInstance(spikes, torch.Tensor)
        self.assertGreater(spikes.sum().item(), 0)
        self.assertAlmostEqual(sparsity, zero_fraction(spikes))

    def test_leaky_integrator_is_not_an_activation_layer(self):
        """Test that non-spiking leaky integrators are ignored."""
        net = norse.SequentialState(
            nn.Linear(6, 12), norse.LIF(), nn.Linear(12, 2), norse.LI()
        )
        layers = [layer["layer"] for layer in NorseModel(net).activation_layers()]
        self.assertEqual(layers, [net[1]])

    def test_net_is_in_eval_mode(self):
        """Test that the wrapped network is set to eval mode on init."""
        net = CellSNN(norse.LIFCell())
        NorseModel(net)
        self.assertFalse(net.training)

    def test_net_returns_underlying_network(self):
        """Test that __net__ returns the original network."""
        net = CellSNN(norse.LIFCell())
        self.assertIs(NorseModel(net).__net__(), net)

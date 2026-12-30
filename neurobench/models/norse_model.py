from norse.torch.module.leaky_integrator import LI, LICell
from norse.torch.module.leaky_integrator_box import LIBoxCell
from norse.torch.module.snn import SNN, SNNCell, SNNRecurrent, SNNRecurrentCell
from .neurobench_model import NeuroBenchModel

# Leaky integrators subclass SNN/SNNCell, but output membrane voltages, not spikes
NON_SPIKING_LAYERS = (LI, LICell, LIBoxCell)


class NorseModel(NeuroBenchModel):
    """
    The NorseModel class wraps a Norse network and ensures that its spiking layers are
    recognized by downstream NeuroBench components.

    Leaky integrators (LI, LICell, LIBoxCell) output membrane voltages, not spikes, so
    they are never counted as activation layers.

    """

    def __init__(self, net):
        """
        Init using a trained network.

        Args:
            net: A trained Norse network. It is called once per batch and must handle
                the time dimension itself. Norse layers such as LIF expect time first,
                while NeuroBench data is batch first.

        """
        super().__init__()

        self.net = net
        self.net.eval()

        # add the base classes of the Norse neuron layers as activation modules
        for module in (SNN, SNNCell, SNNRecurrent, SNNRecurrentCell):
            self.add_activation_module(module)

    def activation_layers(self):
        """
        Retrieve all activation layers in the network, except non-spiking integrators.

        Returns:
            list: Activation layers.

        """
        return [
            layer
            for layer in super().activation_layers()
            if not isinstance(layer["layer"], NON_SPIKING_LAYERS)
        ]

    def __call__(self, data):
        """
        Executes the forward pass of the Norse network.

        Args:
            data: A PyTorch tensor of shape (batch, timesteps, ...)

        Returns:
            output: The network output, without the state if the network returns
                a tuple (output, state).

        """
        output = self.net(data)
        return output[0] if isinstance(output, tuple) else output

    def __net__(self):
        """Returns the underlying network."""
        return self.net

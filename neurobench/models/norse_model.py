import torch.nn as nn
from norse.torch.module.leaky_integrator import LI, LICell
from norse.torch.module.leaky_integrator_box import LIBoxCell
from norse.torch.module.snn import SNN, SNNCell, SNNRecurrent, SNNRecurrentCell
from neurobench.hooks.layer import LayerHook
from neurobench.hooks.neuron import NeuronHook
from .neurobench_model import NeuroBenchModel

# Base classes of the Norse neuron layers
NEURON_LAYERS = (SNN, SNNCell, SNNRecurrent, SNNRecurrentCell)

# Leaky integrators subclass SNN/SNNCell, but output membrane voltages, not spikes
NON_SPIKING_LAYERS = (LI, LICell, LIBoxCell)


def _neuron_state(state):
    """Returns the state with the membrane voltage, nested in refractory layers."""
    return getattr(state, "lif", state)


def _weight_hook(weights):
    """Returns a hook for a weight matrix, stored as the linear layer it represents."""
    layer = nn.Linear(weights.shape[1], weights.shape[0], bias=False)
    layer.weight = nn.Parameter(weights.detach())
    return LayerHook(layer)


class NorseModel(NeuroBenchModel):
    """
    The NorseModel class wraps a Norse network and ensures that its spiking layers are
    recognized by downstream NeuroBench components.

    Leaky integrators (LI, LICell, LIBoxCell) output membrane voltages, not spikes, so
    they are never counted as activation layers. Their membrane updates are counted.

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

        # add the Norse neuron layers as activation modules
        for module in NEURON_LAYERS:
            self.add_activation_module(module)

        # layers with the function that _record_steps replaced
        self._original_functions = []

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

    def register_hooks(self):
        """Registers hooks for the model, including the membrane voltages and recurrent
        weights that Norse layers handle internally."""
        super().register_hooks()

        # Leaky integrators have a membrane voltage, but no spikes to store
        for layer in super().activation_layers():
            if isinstance(layer["layer"], NON_SPIKING_LAYERS):
                hook = NeuronHook(None, layer["layer_name"])
                hook.layer = layer["layer"]
                self.activation_hooks.append(hook)

        for hook in self.activation_hooks:
            if isinstance(hook.layer, NEURON_LAYERS):
                self._record_steps(hook)

    def _record_steps(self, hook):
        """
        Wraps the function that a Norse layer calls at each timestep with the input and
        the state, to store the values needed by the metrics.

        Args:
            hook: The NeuronHook of the layer.

        """
        layer = hook.layer
        # LIFMC cells have no activation function, their forward does a single timestep
        name = "forward" if layer.activation is None else "activation"
        original = getattr(layer, name)
        recurrent = isinstance(layer, (SNNRecurrent, SNNRecurrentCell))
        if recurrent:
            input_hook = _weight_hook(layer.input_weights)
            recurrent_hook = _weight_hook(layer.recurrent_weights)
            self.connection_hooks.extend([input_hook, recurrent_hook])

        def record_step(input_tensor, state=None, *args):
            if state is None:
                state = layer.state_fallback(input_tensor)
            output, new_state = original(input_tensor, state, *args)
            hook.pre_fire_mem_potential.append(_neuron_state(state).v)
            hook.post_fire_mem_potential.append(_neuron_state(new_state).v)
            if recurrent:
                input_hook.inputs.append((input_tensor,))
                recurrent_hook.inputs.append((_neuron_state(state).z,))
            return output, new_state

        setattr(layer, name, record_step)
        self._original_functions.append((layer, name, original))

    def _restore_functions(self):
        """Restores the original functions of the Norse layers."""
        while self._original_functions:
            layer, name, original = self._original_functions.pop()
            if name == "forward":
                # forward belongs to the class, so only the replacement is removed
                vars(layer).pop("forward", None)
            else:
                layer.activation = original

    def close_hooks(self):
        """Closes all the hooks and restores the Norse layers."""
        super().close_hooks()
        self._restore_functions()

    def cleanup_hooks(self):
        """Resets and closes all the hooks and restores the Norse layers."""
        super().cleanup_hooks()
        self._restore_functions()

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

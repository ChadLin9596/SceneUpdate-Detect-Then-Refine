from .models import SimpleFlow

# fmt: off
_REGISTRY = {
    "simple_flow":  SimpleFlow,
}
# fmt: on


def get_model(name, *args, **kwargs):

    cls = _REGISTRY[name]
    model = cls(*args, **kwargs)
    return model

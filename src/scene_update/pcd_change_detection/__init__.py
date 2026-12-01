from .ME_CPT import ME_CPT

# fmt: off
_REGISTRY = {
    "ME_CPT":  ME_CPT,
}
# fmt: on


def get_model(name, *args, **kwargs):

    cls = _REGISTRY[name]
    model = cls(*args, **kwargs)
    return model

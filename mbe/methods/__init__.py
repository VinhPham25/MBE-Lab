"""Registry of connectivity methods.

METHODS maps a name to a function that returns (values, reason), where values holds
the 20 directed connections and reason explains any missing ones.
"""
METHODS = {}


def register(name):
    def add(function):
        if name in METHODS:
            raise ValueError(f"Method already registered: {name}")
        METHODS[name] = function
        return function
    return add


from . import existing  # noqa: E402,F401  (fills METHODS)

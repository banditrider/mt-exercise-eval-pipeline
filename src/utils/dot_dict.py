"""Utility class for dictionary with dot notation access.

This module provides a DotDict class that allows both dictionary-style and dot notation
access to nested dictionaries, making configuration and data structures more convenient to work with.

Example:
    >>> data = {"a": {"b": 1}}
    >>> d = DotDict(data)
    >>> d.a.b
    1
    >>> d["a"]["b"]
    1
    >>> list(d.keys())
    ["a"]
"""

from typing import Any, Dict, Iterator


class DotDict:
    """Dictionary that supports both dot notation and dictionary-style access to nested dictionaries.

    This class wraps a dictionary and allows its values to be accessed either using
    standard dictionary notation (d["key"]) or using attribute notation (d.key).
    It also maintains this behavior for nested dictionaries.

    Attributes:
        __dict__: The underlying dictionary storing the key-value pairs.
    """

    def __init__(self, dictionary: Dict[str, Any]) -> None:
        """Initialize a DotDict with a dictionary.

        Args:
            dictionary: A dictionary to wrap with dot notation access.
        """
        self.__dict__.update(
            {k: DotDict(v) if isinstance(v, dict) else v for k, v in dictionary.items()}
        )

    def __getitem__(self, key: str) -> Any:
        """Enable dictionary-style access with d["key"].

        Args:
            key: The key to look up.

        Returns:
            The value associated with the key.

        Raises:
            KeyError: If the key doesn't exist.
        """
        return self.__dict__[key]

    def __getattr__(self, key: str) -> Any:
        """Enable attribute-style access with d.key.

        This method is called when an attribute lookup has not found the attribute
        in the usual places.

        Args:
            key: The attribute name to look up.

        Returns:
            The value associated with the key.

        Raises:
            AttributeError: If the key doesn't exist.
        """
        try:
            return self.__dict__[key]
        except KeyError as e:
            raise AttributeError(f"'DotDict' object has no attribute '{key}'") from e

    def __iter__(self) -> Iterator[str]:
        """Support iteration over keys.

        Returns:
            An iterator over the dictionary's keys.
        """
        return iter(self.__dict__)

    def __len__(self) -> int:
        """Support len() function.

        Returns:
            The number of items in the dictionary.
        """
        return len(self.__dict__)

    def keys(self):
        """Return dictionary keys.

        Returns:
            A view of the dictionary's keys.
        """
        return self.__dict__.keys()

    def values(self):
        """Return dictionary values.

        Returns:
            A view of the dictionary's values.
        """
        return self.__dict__.values()

    def items(self):
        """Return dictionary items.

        Returns:
            A view of the dictionary's items.
        """
        return self.__dict__.items()

    def get(self, key: str, default: Any = None) -> Any:
        """Get value with default.

        Args:
            key: The key to look up.
            default: The value to return if key is not found.

        Returns:
            The value associated with key if key is in the dictionary, else default.
        """
        return self.__dict__.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Convert back to a regular dictionary.

        This method recursively converts all nested DotDict instances back to
        regular dictionaries.

        Returns:
            A regular dictionary with all nested DotDicts converted.
        """
        return {k: v.to_dict() if isinstance(v, DotDict) else v for k, v in self.__dict__.items()}

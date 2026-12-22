"""
Singleton metaclass for creating singleton classes. Singleton classes allow only one instance of
the class to be created. This is useful for managing shared resources or configurations across
an application.
"""

import threading
from abc import ABCMeta


class SingletonMeta(type):
    """
    SingletonMeta is a metaclass that ensures a class has only one instance and provides a global
    """

    _instances = {}  # Dictionary to hold the instance reference for each class.
    _lock = threading.Lock()  # A lock to ensure thread-safe singleton instantiation.

    def __call__(cls, *args, **kwargs):
        """
        Acquire the lock to make sure that only one thread can enter this block at a time.
        s
        Parameters
        ----------
        args : Any
            Variadic arguments
        kwargs : Any
            Keyword arguments

        """
        with cls._lock:
            # Check if the instance already exists for the class.
            if cls not in cls._instances:
                # If not, create the instance and store it in the _instances dictionary.
                cls._instances[cls] = super().__call__(*args, **kwargs)
        # Return the instance.
        return cls._instances[cls]


class SingletonABCMeta(ABCMeta, SingletonMeta):
    def __new__(cls, name, bases, namespace):
        """
        Create a new class using the combined metaclasses.

        Parameters
        ----------
        name : Any
        bases : Any
        namespace : Any

        """
        return super().__new__(cls, name, bases, namespace)

import threading
from abc import ABC, abstractmethod
import pytest

from data_analysis._singleton import SingletonABCMeta



    
# --- Helper class used across tests ---
class MySingleton(ABC, metaclass=SingletonABCMeta):
    @abstractmethod
    def do_something(self): ...

class ConcreteSingleton(MySingleton):
    def do_something(self):
        return "done"


# --- Tests ---
def test_singleton_returns_same_instance():
    """Only one instance should ever be created."""
    instance_1 = ConcreteSingleton()
    instance_2 = ConcreteSingleton()

    assert instance_1 is instance_2


def test_singleton_thread_safety():
    """Concurrent calls from multiple threads must return the same instance."""
    instances = []
    barrier = threading.Barrier(10)  # Sync all threads to start simultaneously

    def create_instance():
        barrier.wait()  # All threads wait here, then proceed at the same time
        instances.append(ConcreteSingleton())

    threads = [threading.Thread(target=create_instance) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(i is instances[0] for i in instances)

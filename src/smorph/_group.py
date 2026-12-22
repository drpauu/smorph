"""Lazy, cached access to one HDF5 group.

Every component of a neuron reads its datasets through a :class:`Group`. A dataset is read the first
time it is asked for, and the array is kept. A range of rows is read from the file alone, unless the
whole dataset is already in memory, in which case it is a view of that array.

:meth:`Group.preload` reads every dataset and attribute of the group and of its subgroups, after
which the group no longer needs the file.
"""

from __future__ import annotations

from typing import Any

import h5py
import numpy as np


def decode(value: Any) -> Any:
    """Converts an HDF5 attribute value to a plain Python or NumPy value."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "OS":
            return [decode(item) for item in value.tolist()]
        return value
    if isinstance(value, np.generic):
        return value.item()
    return value


def freeze(array: Any) -> Any:
    """Makes an array read-only, and returns it. The arrays that a reader keeps are shared by every caller, so a
    write to one would change what the others read; copy an array (``array.copy()``) to change it."""
    if isinstance(array, np.ndarray):
        array.flags.writeable = False
    return array


def _read_dataset(dataset: h5py.Dataset, selection: Any = ()) -> np.ndarray:
    if h5py.check_string_dtype(dataset.dtype) is not None:
        return np.asarray(dataset.asstr()[selection], dtype=str)
    return dataset[selection]


class Group:
    """One HDF5 group, read lazily, with its datasets cached once read."""

    def __init__(self, group: h5py.Group):
        self._h5: h5py.Group | None = group
        #: The path of the group in its file, and the path of the file: they stay when the file is closed, so
        #: that another reader of HDF5 files (MorphIO) can open the group.
        self.path: str = group.name
        self.filename: str = group.file.filename
        self._arrays: dict[str, np.ndarray] = {}
        self._attributes: dict[str, dict[str, Any]] = {}
        self._children: dict[str, Group] = {}
        self._handles: dict[str, h5py.Dataset] = {}
        # Filled by preload(): the names of the datasets and of the subgroups.
        self._datasets: set[str] | None = None
        self._groups: set[str] | None = None

    # The file -------------------------------------------------------------------------------------

    @property
    def preloaded(self) -> bool:
        """Whether the group is held in memory (read by ``load_all``) instead of in an open file."""
        return self._h5 is None

    def _file_group(self) -> h5py.Group:
        if self._h5 is None or not self._h5:
            raise ValueError(f"The file of [ {self.path} ] is closed; use load_all() to keep the data.")
        return self._h5

    def _dataset(self, name: str) -> h5py.Dataset:
        # The handle is kept: HDF5 keeps its chunk cache per open dataset, so reopening it for every
        # range of rows would decompress the same chunks again.
        if self._h5 is None:  # preloaded: everything it has is in memory, so the name is not in the file
            raise KeyError(f"[ {self.path}/{name} ] is not in the file.")
        group = self._file_group()
        if name not in self._handles:
            item = group[name]
            if not isinstance(item, h5py.Dataset):
                raise KeyError(f"[ {self.path}/{name} ] is not a dataset.")
            self._handles[name] = item
        return self._handles[name]

    # Members --------------------------------------------------------------------------------------

    def _resolve(self, path: str) -> tuple[Group, str]:
        head, _, rest = path.strip("/").rpartition("/")
        return (self.child(head) if head else self), rest

    def __contains__(self, path: str) -> bool:
        head, _, rest = path.strip("/").partition("/")
        if rest:
            return self.is_group(head) and rest in self.child(head)
        if self._h5 is None:
            assert self._datasets is not None and self._groups is not None
            return head in self._datasets or head in self._groups
        return head in self._file_group()

    def keys(self) -> list[str]:
        """The names of the datasets and subgroups of the group."""
        if self._h5 is None:
            assert self._datasets is not None and self._groups is not None
            return sorted(self._datasets | self._groups)
        return list(self._file_group().keys())

    def is_group(self, name: str) -> bool:
        """Whether ``name`` is a subgroup of this group."""
        if self._h5 is None:
            assert self._groups is not None
            return name in self._groups
        group = self._file_group()
        return name in group and isinstance(group[name], h5py.Group)

    def child(self, path: str) -> Group:
        """The subgroup at ``path`` (``a/b`` is allowed)."""
        head, _, rest = path.strip("/").partition("/")
        if head not in self._children:
            if self._h5 is None or not self.is_group(head):
                raise KeyError(f"[ {self.path}/{head} ] is not a group.")
            self._children[head] = Group(self._file_group()[head])
        group = self._children[head]
        return group.child(rest) if rest else group

    # Data -----------------------------------------------------------------------------------------

    def read(self, path: str) -> np.ndarray:
        """The whole dataset at ``path``, read once and cached. A string dataset is decoded."""
        group, name = self._resolve(path)
        if group is not self:
            return group.read(name)
        if name not in self._arrays:
            if self._h5 is None:
                raise KeyError(f"[ {self.path}/{name} ] is not in the file.")
            self._arrays[name] = freeze(_read_dataset(self._dataset(name)))
        return self._arrays[name]

    def rows(self, path: str, start: int, stop: int) -> np.ndarray:
        """Rows ``start:stop`` of a dataset: a view when it is cached, else a read of those rows."""
        group, name = self._resolve(path)
        if group is not self:
            return group.rows(name, start, stop)
        if name in self._arrays:
            return self._arrays[name][start:stop]
        return _read_dataset(self._dataset(name), np.s_[int(start) : int(stop)])

    def row(self, path: str, index: int) -> np.ndarray:
        """Row ``index`` of a dataset."""
        return self.rows(path, index, index + 1)[0]

    def shape(self, path: str) -> tuple[int, ...]:
        """The shape of a dataset (``path`` may go through subgroups), without reading it."""
        group, name = self._resolve(path)
        if group is not self:
            return group.shape(name)
        if name in self._arrays:
            return self._arrays[name].shape
        return self._dataset(name).shape

    def attributes(self, path: str = "") -> dict[str, Any]:
        """The attributes of the group, or of the dataset or subgroup at ``path``, decoded."""
        path = path.strip("/")
        if not path:
            if "" not in self._attributes:
                self._attributes[""] = {k: freeze(decode(v)) for k, v in self._file_group().attrs.items()}
            return self._attributes[""]
        group, name = self._resolve(path)
        if group is not self:
            return group.attributes(name)
        if self.is_group(name):
            return self.child(name).attributes()
        if name not in self._attributes:
            self._attributes[name] = {k: freeze(decode(v)) for k, v in self._dataset(name).attrs.items()}
        return self._attributes[name]

    # Preloading -----------------------------------------------------------------------------------

    def preload(self, exclude: tuple[str, ...] = ()) -> None:
        """Reads everything in the group (except the members in ``exclude``) and drops the file."""
        if self._h5 is None:
            return
        group = self._file_group()
        datasets, groups = set(), set()
        for name, item in group.items():
            if name in exclude:
                continue
            if isinstance(item, h5py.Group):
                groups.add(name)
                self.child(name).preload()
            else:
                datasets.add(name)
                self.read(name)
                self.attributes(name)
        self.attributes()
        self._datasets, self._groups = datasets, groups
        self._handles.clear()
        self._h5 = None

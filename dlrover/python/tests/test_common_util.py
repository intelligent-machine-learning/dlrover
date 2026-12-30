# Copyright 2024 The DLRover Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pickle
import socket
import sys
import unittest
from unittest import mock

import dlrover.python.util.common_util as cu
import dlrover.python.util.dlrover_pickle as dlrover_pickle
import dlrover.python.common.comm as comm
from dlrover.python.common import comm as comm_module
from dlrover.python.common.comm import KeyValuePair


def _stack_global_payload(module, name, arg):
    """Pickle bytes that REDUCEs `module.name` with a single bytes argument,
    the same shape as a STACK_GLOBAL whitelist-bypass payload."""
    out = bytearray(b"\x80\x04")
    out += b"\x8c" + bytes([len(module)]) + module.encode()
    out += b"\x8c" + bytes([len(name)]) + name.encode() + b"\x93"
    out += b"\x42" + len(arg).to_bytes(4, "little") + arg
    return bytes(out) + b"\x85\x52\x2e"


class CommonUtilTest(unittest.TestCase):
    def test_get_dlrover_version(self):
        self.assertIsNotNone(cu.get_dlrover_version())
        self.assertNotEqual(cu.get_dlrover_version(), "Unknown")

    def test_is_port_in_use(self):
        self.assertFalse(cu.is_port_in_use(65530))

    def test_find_free_port(self):
        port = cu.find_free_port()
        self.assertTrue(port > 0)
        port = cu.find_free_port_in_range(50001, 65535)
        self.assertTrue(port > 50000)

        port = cu.find_free_port_in_range(50001, 65535, False)
        self.assertTrue(port > 50000)

        ports = []
        for i in range(20):
            ports.append(20000 + i)
        port = cu.find_free_port_in_set(ports)
        self.assertTrue(port in ports)

        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 10000))
        with self.assertRaises(RuntimeError):
            cu.find_free_port_in_set([10000])
        with self.assertRaises(RuntimeError):
            cu.find_free_port_in_range(10000, 10000)
        s.close()

    def test_find_free_port_for_hccl(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 64003))
        port = cu.find_free_port_for_hccl()
        self.assertEqual(port, 64004)

    def test_dlrover_pickle(self):
        msg = KeyValuePair("foo", "bar".encode())
        pickled = pickle.dumps(msg)

        with self.assertRaises(TypeError):
            dlrover_pickle.loads("test message")

        self.assertEqual(msg, dlrover_pickle.loads(pickled))

    def test_dlrover_pickle_whitelist_covers_comm(self):
        # Pairwise whitelist must list every class defined in comm.py so a
        # newly added message cannot silently fail to deserialize.
        comm_classes = {
            name
            for name, value in vars(comm_module).items()
            if isinstance(value, type)
            and value.__module__ == comm_module.__name__
        }
        self.assertEqual(
            dlrover_pickle.whitelist,
            {(comm_module.__name__, name) for name in comm_classes},
        )

    def test_dlrover_pickle_rejects_non_whitelisted_class(self):
        # A module-level check passes here, but the dotted name walks
        # attributes to stdlib pickle.loads. The pair check must reject it.
        module = comm_module.__name__
        name = "pickle.pickle.loads"
        # Probe only: eval("6*7") would return 42 if the bypass worked.
        inner = b"cbuiltins\neval\n(S'6*7'\ntR."
        with self.assertRaises(pickle.UnpicklingError):
            dlrover_pickle.loads(_stack_global_payload(module, name, inner))

        with self.assertRaises(pickle.UnpicklingError):
            dlrover_pickle.loads(_stack_global_payload("os", "system", b"id"))

    def test_dlrover_pickle_rejects_unimported_whitelisted_module(self):
        # A whitelisted pair whose module is not imported must be rejected
        # rather than resolved through some other lookup.
        pickled = pickle.dumps(KeyValuePair("foo", b"bar"))
        with mock.patch.dict(sys.modules):
            sys.modules.pop(comm_module.__name__)
            with self.assertRaises(pickle.UnpicklingError):
                dlrover_pickle.loads(pickled)

    def test_dlrover_pickle_roundtrip_comm_messages(self):
        for name in sorted(n for (_m, n) in dlrover_pickle.whitelist):
            cls = getattr(comm, name)
            if not hasattr(cls, "__dataclass_fields__"):
                continue
            message = cls()
            self.assertIsInstance(
                dlrover_pickle.loads(pickle.dumps(message)), cls
            )

    def test_get_class_by_module_and_class_name(self):
        self.assertIsNotNone(
            cu.get_class_by_module_and_class_name(
                self.__module__, self.__class__.__name__
            )
        )

    def test_get_methods_by_class(self):
        class TestCls(object):
            def __m0(self):
                pass

            def _m1(self):
                pass

            def m2(self):
                pass

            def m3(self):
                pass

            @property
            def m4(self):
                pass

        self.assertEqual(len(cu.get_methods_by_class(TestCls)), 2)
        self.assertEqual(cu.get_methods_by_class(TestCls)[0][0], "m2")
        self.assertEqual(cu.get_methods_by_class(TestCls)[1][0], "m3")

        self.assertEqual(
            len(cu.get_methods_by_class(TestCls, with_protect=True)), 4
        )
        self.assertEqual(
            cu.get_methods_by_class(TestCls, with_protect=True)[0][0],
            "_TestCls__m0",
        )
        self.assertEqual(
            cu.get_methods_by_class(TestCls, with_protect=True)[1][0], "_m1"
        )
        self.assertEqual(
            cu.get_methods_by_class(TestCls, with_protect=True)[2][0], "m2"
        )
        self.assertEqual(
            cu.get_methods_by_class(TestCls, with_protect=True)[3][0], "m3"
        )


if __name__ == "__main__":
    unittest.main()

/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/python/bytes_dtype.h"

#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "nanobind/nanobind.h"
#include "xla/python/nb_numpy.h"
#include "xla/python/safe_static_init.h"

// Define a file-local ufunc API table so we can register equal/not_equal ufuncs
// without modifying the shared TSL numpy header.
#define PY_UFUNC_UNIQUE_SYMBOL _xla_bytes_dtype_ufunc_api
#include "numpy/dtype_api.h"
#include "xla/tsl/python/lib/core/numpy.h"

namespace xla {
namespace {

namespace nb = nanobind;

constexpr const char* kInterpreterDescrKey = "_xla_bytes_dtype";
constexpr const char* kInterpreterReduceFnKey = "_xla_bytes_dtype_reduce_fn";

// Cached per-DSO handle to the process-global BytesDType descriptor and its
// PyArray_DTypeMeta type pointer.
struct BytesDTypeState {
  nb_dtype descr;
  PyTypeObject* dtype_type = nullptr;
};

std::atomic<PyTypeObject*> g_cached_dtype_type{nullptr};

PyTypeObject BytesScalarType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    /*tp_name=*/"xla.bytes_scalar",
    /*tp_basicsize=*/sizeof(PyObject),
    /*tp_itemsize=*/0,
    /*tp_dealloc=*/nullptr,
    /*tp_vectorcall_offset=*/0,
    /*tp_getattr=*/nullptr,
    /*tp_setattr=*/nullptr,
    /*tp_as_async=*/nullptr,
    /*tp_repr=*/nullptr,
    /*tp_as_number=*/nullptr,
    /*tp_as_sequence=*/nullptr,
    /*tp_as_mapping=*/nullptr,
    /*tp_hash=*/nullptr,
    /*tp_call=*/nullptr,
    /*tp_str=*/nullptr,
    /*tp_getattro=*/nullptr,
    /*tp_setattro=*/nullptr,
    /*tp_as_buffer=*/nullptr,
    /*tp_flags=*/Py_TPFLAGS_DEFAULT,
    /*tp_doc=*/"Placeholder scalar type for BytesDType.",
};

PyArray_Descr* g_local_bytes_descr = nullptr;

PyObject* BytesDTypeRepr(PyObject* /*self*/) {
  return PyUnicode_FromString("BytesDType()");
}

PyObject* BytesDTypeStr(PyObject* /*self*/) {
  return PyUnicode_FromString("bytes");
}

PyArray_Descr* BytesDTypeDefaultDescr(PyArray_DTypeMeta* cls) {
  if (g_local_bytes_descr != nullptr) {
    Py_INCREF(g_local_bytes_descr);
    return g_local_bytes_descr;
  }
  auto* descr =
      PyObject_New(PyArray_Descr, reinterpret_cast<PyTypeObject*>(cls));
  if (descr == nullptr) {
    return nullptr;
  }
  std::memset(reinterpret_cast<char*>(descr) + sizeof(PyObject), 0,
              sizeof(PyArray_Descr) - sizeof(PyObject));
  Py_INCREF(&BytesScalarType);
  descr->typeobj = &BytesScalarType;
  descr->kind = 'y';
  descr->type = 'y';
  descr->byteorder = '|';
  // NPY_LIST_PICKLE is required so NumPy pickles arrays element-by-element via
  // getitem instead of serialising raw PyObject* pointer bytes.
  descr->flags = NPY_NEEDS_INIT | NPY_NEEDS_PYAPI | NPY_ITEM_REFCOUNT |
                 NPY_ITEM_IS_POINTER | NPY_USE_GETITEM | NPY_LIST_PICKLE;
  descr->type_num = -1;
  descr->elsize = sizeof(PyObject*);
  descr->alignment = alignof(PyObject*);
  descr->hash = -1;
  g_local_bytes_descr = descr;
  Py_INCREF(g_local_bytes_descr);
  return descr;
}

PyObject* BytesDTypeNew(PyTypeObject* subtype, PyObject* args, PyObject* kwds) {
  if (PyTuple_GET_SIZE(args) != 0 ||
      (kwds != nullptr && PyDict_Size(kwds) != 0)) {
    PyErr_SetString(PyExc_TypeError, "BytesDType() takes no arguments");
    return nullptr;
  }
  return reinterpret_cast<PyObject*>(
      BytesDTypeDefaultDescr(reinterpret_cast<PyArray_DTypeMeta*>(subtype)));
}

PyArray_Descr* BytesDTypeCommonInstance(PyArray_Descr* d1,
                                        PyArray_Descr* /*d2*/) {
  Py_INCREF(d1);
  return d1;
}

PyArray_DTypeMeta* BytesDTypeCommonDType(PyArray_DTypeMeta* cls,
                                         PyArray_DTypeMeta* other) {
  if (cls == other) {
    Py_INCREF(cls);
    return cls;
  }
  Py_INCREF(Py_NotImplemented);
  return reinterpret_cast<PyArray_DTypeMeta*>(Py_NotImplemented);
}

PyArray_Descr* BytesDTypeEnsureCanonical(PyArray_Descr* descr) {
  Py_INCREF(descr);
  return descr;
}

PyObject* BytesDTypeGetItem(PyArray_Descr* /*descr*/, char* data) {
  PyObject* obj = nullptr;
  std::memcpy(&obj, data, sizeof(PyObject*));
  if (obj == nullptr) {
    return PyBytes_FromStringAndSize("", 0);
  }
  Py_INCREF(obj);
  return obj;
}

int BytesDTypeSetItem(PyArray_Descr* /*descr*/, PyObject* item, char* data) {
  if (!PyBytes_Check(item)) {
    PyErr_Format(PyExc_TypeError,
                 "BytesDType elements must be bytes, got %.100s",
                 Py_TYPE(item)->tp_name);
    return -1;
  }
  PyObject* old = nullptr;
  std::memcpy(&old, data, sizeof(PyObject*));
  Py_INCREF(item);
  std::memcpy(data, &item, sizeof(PyObject*));
  Py_XDECREF(old);
  return 0;
}

int BytesDTypeClearLoop(void* /*traverse_context*/,
                        const PyArray_Descr* /*descr*/, char* data,
                        npy_intp size, npy_intp stride,
                        NpyAuxData* /*auxdata*/) {
  for (npy_intp i = 0; i < size; ++i, data += stride) {
    PyObject* obj = nullptr;
    std::memcpy(&obj, data, sizeof(PyObject*));
    if (obj != nullptr) {
      PyObject* null_ptr = nullptr;
      std::memcpy(data, &null_ptr, sizeof(PyObject*));
      Py_DECREF(obj);
    }
  }
  return 0;
}

int BytesDTypeGetClearLoop(void* /*traverse_context*/,
                           const PyArray_Descr* /*descr*/, int /*aligned*/,
                           npy_intp /*fixed_stride*/,
                           PyArrayMethod_TraverseLoop** out_loop,
                           NpyAuxData** out_auxdata,
                           NPY_ARRAYMETHOD_FLAGS* flags) {
  *out_loop = &BytesDTypeClearLoop;
  *out_auxdata = nullptr;
  *flags = NPY_METH_REQUIRES_PYAPI;
  return 0;
}

int BytesDTypeFillZeroLoop(void* /*traverse_context*/,
                           const PyArray_Descr* /*descr*/, char* data,
                           npy_intp size, npy_intp stride,
                           NpyAuxData* /*auxdata*/) {
  PyObject* null_ptr = nullptr;
  for (npy_intp i = 0; i < size; ++i, data += stride) {
    std::memcpy(data, &null_ptr, sizeof(PyObject*));
  }
  return 0;
}

int BytesDTypeGetFillZeroLoop(void* /*traverse_context*/,
                              const PyArray_Descr* /*descr*/, int /*aligned*/,
                              npy_intp /*fixed_stride*/,
                              PyArrayMethod_TraverseLoop** out_loop,
                              NpyAuxData** out_auxdata,
                              NPY_ARRAYMETHOD_FLAGS* flags) {
  *out_loop = &BytesDTypeFillZeroLoop;
  *out_auxdata = nullptr;
  *flags = NPY_METH_NO_FLOATINGPOINT_ERRORS;
  return 0;
}

int BytesDTypeWithinCastLoop(PyArrayMethod_Context* /*context*/,
                             char* const data[], npy_intp const dimensions[],
                             npy_intp const strides[],
                             NpyAuxData* /*auxdata*/) {
  char* src = data[0];
  char* dst = data[1];
  const npy_intp src_stride = strides[0];
  const npy_intp dst_stride = strides[1];
  const npy_intp n = dimensions[0];
  for (npy_intp i = 0; i < n; ++i, src += src_stride, dst += dst_stride) {
    PyObject* src_obj = nullptr;
    PyObject* dst_obj = nullptr;
    std::memcpy(&src_obj, src, sizeof(PyObject*));
    std::memcpy(&dst_obj, dst, sizeof(PyObject*));
    Py_XINCREF(src_obj);
    std::memcpy(dst, &src_obj, sizeof(PyObject*));
    Py_XDECREF(dst_obj);
  }
  return 0;
}

absl::string_view ViewFromSlot(const char* data) {
  PyObject* obj = nullptr;
  std::memcpy(&obj, data, sizeof(PyObject*));
  if (obj == nullptr) {
    return absl::string_view();
  }
  return absl::string_view(PyBytes_AS_STRING(obj), PyBytes_GET_SIZE(obj));
}

int BytesDTypeCompare(const void* a, const void* b, void* /*arr*/) {
  absl::string_view sa = ViewFromSlot(static_cast<const char*>(a));
  absl::string_view sb = ViewFromSlot(static_cast<const char*>(b));
  const size_t min_len = std::min(sa.size(), sb.size());
  if (min_len > 0) {
    int cmp = std::memcmp(sa.data(), sb.data(), min_len);
    if (cmp != 0) {
      return cmp < 0 ? -1 : 1;
    }
  }
  if (sa.size() == sb.size()) return 0;
  return sa.size() < sb.size() ? -1 : 1;
}

npy_bool BytesDTypeNonZero(void* data, void* /*arr*/) {
  return !ViewFromSlot(static_cast<const char*>(data)).empty();
}

template <bool kInvert>
int BytesDTypeEqualLoop(PyArrayMethod_Context* /*context*/, char* const data[],
                        npy_intp const dimensions[], npy_intp const strides[],
                        NpyAuxData* /*auxdata*/) {
  char* in0 = data[0];
  char* in1 = data[1];
  char* out = data[2];
  const npy_intp s0 = strides[0];
  const npy_intp s1 = strides[1];
  const npy_intp so = strides[2];
  const npy_intp n = dimensions[0];
  for (npy_intp i = 0; i < n; ++i, in0 += s0, in1 += s1, out += so) {
    const bool eq = (ViewFromSlot(in0) == ViewFromSlot(in1));
    *reinterpret_cast<npy_bool*>(out) = kInvert ? !eq : eq;
  }
  return 0;
}

PyObject* BytesDTypeReduce(PyObject* /*self*/, PyObject* /*args*/) {
  PyObject* interp_dict = PyInterpreterState_GetDict(PyInterpreterState_Get());
  PyObject* fn =
      interp_dict != nullptr
          ? PyDict_GetItemString(interp_dict, kInterpreterReduceFnKey)
          : nullptr;
  if (fn == nullptr) {
    PyErr_SetString(PyExc_RuntimeError,
                    "BytesDType pickle hook is not registered in this "
                    "interpreter.");
    return nullptr;
  }
  PyObject* empty_args = PyTuple_New(0);
  if (empty_args == nullptr) {
    return nullptr;
  }
  PyObject* result = PyTuple_Pack(2, fn, empty_args);
  Py_DECREF(empty_args);
  return result;
}

PyMethodDef BytesDTypeMethods[] = {
    {"__reduce__", BytesDTypeReduce, METH_NOARGS,
     "Pickle reduction for BytesDType."},
    {nullptr, nullptr, 0, nullptr},
};

PyArray_DTypeMeta BytesDTypeMeta = {{{
    PyVarObject_HEAD_INIT(nullptr, 0)
    /*tp_name=*/"xla.BytesDType",
    /*tp_basicsize=*/sizeof(PyArray_Descr),
    /*tp_itemsize=*/0,
    /*tp_dealloc=*/nullptr,
    /*tp_vectorcall_offset=*/0,
    /*tp_getattr=*/nullptr,
    /*tp_setattr=*/nullptr,
    /*tp_as_async=*/nullptr,
    /*tp_repr=*/BytesDTypeRepr,
    /*tp_as_number=*/nullptr,
    /*tp_as_sequence=*/nullptr,
    /*tp_as_mapping=*/nullptr,
    /*tp_hash=*/nullptr,
    /*tp_call=*/nullptr,
    /*tp_str=*/BytesDTypeStr,
    /*tp_getattro=*/nullptr,
    /*tp_setattro=*/nullptr,
    /*tp_as_buffer=*/nullptr,
    /*tp_flags=*/Py_TPFLAGS_DEFAULT,
    /*tp_doc=*/"Variable-length raw bytes NumPy dtype.",
    /*tp_traverse=*/nullptr,
    /*tp_clear=*/nullptr,
    /*tp_richcompare=*/nullptr,
    /*tp_weaklistoffset=*/0,
    /*tp_iter=*/nullptr,
    /*tp_iternext=*/nullptr,
    /*tp_methods=*/BytesDTypeMethods,
    /*tp_members=*/nullptr,
    /*tp_getset=*/nullptr,
    /*tp_base=*/nullptr,
    /*tp_dict=*/nullptr,
    /*tp_descr_get=*/nullptr,
    /*tp_descr_set=*/nullptr,
    /*tp_dictoffset=*/0,
    /*tp_init=*/nullptr,
    /*tp_alloc=*/nullptr,
    /*tp_new=*/BytesDTypeNew,
}}};

void RegisterEqualityUfunc(PyObject* numpy_mod, const char* ufunc_name,
                           const char* loop_name,
                           PyArrayMethod_StridedLoop* loop_fn) {
  PyObject* ufunc = PyObject_GetAttrString(numpy_mod, ufunc_name);
  CHECK(ufunc != nullptr) << "Failed to look up numpy." << ufunc_name;
  PyArray_DTypeMeta* dtypes[3] = {&BytesDTypeMeta, &BytesDTypeMeta,
                                  &PyArray_BoolDType};
  PyType_Slot slots[] = {
      {NPY_METH_strided_loop, reinterpret_cast<void*>(loop_fn)},
      {NPY_METH_unaligned_strided_loop, reinterpret_cast<void*>(loop_fn)},
      {0, nullptr},
  };
  // NPY_METH_REQUIRES_PYAPI keeps the GIL held while reading PyObject* slots.
  PyArrayMethod_Spec spec = {
      /*name=*/loop_name,
      /*nin=*/2,
      /*nout=*/1,
      /*casting=*/NPY_NO_CASTING,
      /*flags=*/
      static_cast<NPY_ARRAYMETHOD_FLAGS>(NPY_METH_REQUIRES_PYAPI |
                                         NPY_METH_SUPPORTS_UNALIGNED |
                                         NPY_METH_NO_FLOATINGPOINT_ERRORS),
      /*dtypes=*/dtypes,
      /*slots=*/slots,
  };
  CHECK_EQ(PyUFunc_AddLoopFromSpec(ufunc, &spec), 0)
      << "Failed to register " << loop_name;
  Py_DECREF(ufunc);
}

const BytesDTypeState& GetBytesDTypeState() {
  static SafeStatic<BytesDTypeState> state;
  return state.Get([]() {
    auto s = std::make_unique<BytesDTypeState>();
    // Check the interpreter dictionary first so separate extension DSOs
    // (such as jaxlib and pathways) share one NumPy DType registration.
    PyObject* interp_dict =
        PyInterpreterState_GetDict(PyInterpreterState_Get());
    if (interp_dict != nullptr) {
      if (PyObject* existing =
              PyDict_GetItemString(interp_dict, kInterpreterDescrKey);
          existing != nullptr) {
        s->descr = nb::borrow<nb_dtype>(existing);
        s->dtype_type = Py_TYPE(existing);
        g_cached_dtype_type.store(s->dtype_type, std::memory_order_release);
        return s;
      }
    }

    tsl::ImportNumpy();
    auto import_umath_helper = []() -> int {
      import_umath1(-1);
      return 0;
    };
    CHECK_EQ(import_umath_helper(), 0) << "Failed to import NumPy umath API";

    CHECK_EQ(PyType_Ready(&BytesScalarType), 0);

    Py_SET_TYPE(&BytesDTypeMeta, &PyArrayDTypeMeta_Type);
    reinterpret_cast<PyTypeObject*>(&BytesDTypeMeta)->tp_base =
        &PyArrayDescr_Type;
    CHECK_EQ(PyType_Ready(reinterpret_cast<PyTypeObject*>(&BytesDTypeMeta)), 0);

    static PyType_Slot dtype_slots[] = {
        {NPY_DT_default_descr,
         reinterpret_cast<void*>(&BytesDTypeDefaultDescr)},
        {NPY_DT_common_instance,
         reinterpret_cast<void*>(&BytesDTypeCommonInstance)},
        {NPY_DT_common_dtype, reinterpret_cast<void*>(&BytesDTypeCommonDType)},
        {NPY_DT_ensure_canonical,
         reinterpret_cast<void*>(&BytesDTypeEnsureCanonical)},
        {NPY_DT_getitem, reinterpret_cast<void*>(&BytesDTypeGetItem)},
        {NPY_DT_setitem, reinterpret_cast<void*>(&BytesDTypeSetItem)},
        {NPY_DT_get_clear_loop,
         reinterpret_cast<void*>(&BytesDTypeGetClearLoop)},
        {NPY_DT_get_fill_zero_loop,
         reinterpret_cast<void*>(&BytesDTypeGetFillZeroLoop)},
        {NPY_DT_PyArray_ArrFuncs_compare,
         reinterpret_cast<void*>(&BytesDTypeCompare)},
        {NPY_DT_PyArray_ArrFuncs_nonzero,
         reinterpret_cast<void*>(&BytesDTypeNonZero)},
        {0, nullptr},
    };

    static PyType_Slot cast_slots[] = {
        {NPY_METH_strided_loop,
         reinterpret_cast<void*>(&BytesDTypeWithinCastLoop)},
        {NPY_METH_unaligned_strided_loop,
         reinterpret_cast<void*>(&BytesDTypeWithinCastLoop)},
        {0, nullptr},
    };
    static PyArray_DTypeMeta* cast_dtypes[2] = {nullptr, nullptr};
    static PyArrayMethod_Spec cast_spec = {
        /*name=*/"cast_bytes_within_dtype",
        /*nin=*/1,
        /*nout=*/1,
        /*casting=*/NPY_NO_CASTING,
        /*flags=*/
        static_cast<NPY_ARRAYMETHOD_FLAGS>(NPY_METH_REQUIRES_PYAPI |
                                           NPY_METH_SUPPORTS_UNALIGNED |
                                           NPY_METH_NO_FLOATINGPOINT_ERRORS),
        /*dtypes=*/cast_dtypes,
        /*slots=*/cast_slots,
    };
    static PyArrayMethod_Spec* casts[] = {&cast_spec, nullptr};

    PyArrayDTypeMeta_Spec dtype_spec = {
        /*typeobj=*/&BytesScalarType,
        /*flags=*/0,
        /*casts=*/casts,
        /*slots=*/dtype_slots,
        /*baseclass=*/nullptr,
    };
    CHECK_EQ(PyArrayInitDTypeMeta_FromSpec(&BytesDTypeMeta, &dtype_spec), 0)
        << "PyArrayInitDTypeMeta_FromSpec failed for BytesDType";

    PyArray_Descr* descr = BytesDTypeDefaultDescr(&BytesDTypeMeta);
    CHECK(descr != nullptr);
    Py_DECREF(descr);  // g_local_bytes_descr holds the singleton reference.

    PyObject* numpy_mod = PyImport_ImportModule("numpy");
    CHECK(numpy_mod != nullptr);
    RegisterEqualityUfunc(numpy_mod, "equal", "bytes_equal",
                          &BytesDTypeEqualLoop<false>);
    RegisterEqualityUfunc(numpy_mod, "not_equal", "bytes_not_equal",
                          &BytesDTypeEqualLoop<true>);
    Py_DECREF(numpy_mod);

    if (interp_dict != nullptr) {
      CHECK_EQ(PyDict_SetItemString(interp_dict, kInterpreterDescrKey,
                                    reinterpret_cast<PyObject*>(descr)),
               0);
    }
    s->descr = nb::borrow<nb_dtype>(reinterpret_cast<PyObject*>(descr));
    s->dtype_type = Py_TYPE(descr);
    g_cached_dtype_type.store(s->dtype_type, std::memory_order_release);
    return s;
  });
}

PyObject* UnpickleBytesDType(PyObject* /*self*/, PyObject* /*args*/) {
  return BytesDType().release().ptr();
}

}  // namespace

nb_dtype BytesDType() { return GetBytesDTypeState().descr; }

void ExportBytesDType(nb::module_& m) {
  nb_dtype descr = BytesDType();
  m.attr("bytes_dtype") = descr;
  // Use a plain PyCFunction (not nanobind::nb_func) so Python's pickle module
  // serialises the reconstructor by module + name.
  static PyMethodDef kUnpickleMethodDef = {
      "_unpickle_bytes_dtype", UnpickleBytesDType, METH_NOARGS,
      "Pickle reconstructor for BytesDType."};
  PyObject* mod_name = PyObject_GetAttrString(m.ptr(), "__name__");
  CHECK(mod_name != nullptr);
  PyObject* fn = PyCFunction_NewEx(&kUnpickleMethodDef, nullptr, mod_name);
  Py_DECREF(mod_name);
  CHECK(fn != nullptr);
  CHECK_EQ(PyObject_SetAttrString(m.ptr(), "_unpickle_bytes_dtype", fn), 0);
  PyObject* interp_dict = PyInterpreterState_GetDict(PyInterpreterState_Get());
  if (interp_dict != nullptr) {
    CHECK_EQ(PyDict_SetItemString(interp_dict, kInterpreterReduceFnKey, fn), 0);
  }
  Py_DECREF(fn);
}

bool IsBytesDType(PyObject* descr) {
  if (descr == nullptr) {
    return false;
  }
  PyTypeObject* cached = g_cached_dtype_type.load(std::memory_order_acquire);
  if (cached != nullptr) {
    return Py_TYPE(descr) == cached;
  }
  // Avoid eagerly registering BytesDType when checking unrelated dtypes; look
  // up the process-global singleton if another DSO has already registered it.
  PyObject* interp_dict = PyInterpreterState_GetDict(PyInterpreterState_Get());
  if (interp_dict == nullptr) {
    return false;
  }
  PyObject* existing = PyDict_GetItemString(interp_dict, kInterpreterDescrKey);
  if (existing == nullptr) {
    return false;
  }
  PyTypeObject* dtype_type = Py_TYPE(existing);
  g_cached_dtype_type.store(dtype_type, std::memory_order_release);
  return Py_TYPE(descr) == dtype_type;
}

bool IsBytesDType(const nb_dtype& dtype) { return IsBytesDType(dtype.ptr()); }

PyObject* CordToPyBytes(const absl::Cord& cord) {
  const size_t size = cord.size();
  PyObject* obj = PyBytes_FromStringAndSize(nullptr, size);
  if (obj == nullptr) {
    return nullptr;
  }
  char* dst = PyBytes_AS_STRING(obj);
  for (absl::string_view chunk : cord.Chunks()) {
    std::memcpy(dst, chunk.data(), chunk.size());
    dst += chunk.size();
  }
  return obj;
}

absl::Status FillBytesNumpyArray(absl::Span<const absl::Cord> contents,
                                 nb_numpy_ndarray& value) {
  auto* dst_array = reinterpret_cast<PyArrayObject*>(value.ptr());
  CHECK(PyArray_IS_C_CONTIGUOUS(dst_array));
  CHECK_EQ(contents.size(), static_cast<size_t>(PyArray_SIZE(dst_array)));
  char* dst = PyArray_BYTES(dst_array);
  const npy_intp itemsize = PyArray_ITEMSIZE(dst_array);
  for (const absl::Cord& cord : contents) {
    PyObject* py_bytes = CordToPyBytes(cord);
    if (py_bytes == nullptr) {
      PyErr_Clear();
      return absl::InternalError("PyBytes_FromStringAndSize failed");
    }
    PyObject* old = nullptr;
    std::memcpy(&old, dst, sizeof(PyObject*));
    std::memcpy(dst, &py_bytes, sizeof(PyObject*));
    Py_XDECREF(old);
    dst += itemsize;
  }
  return absl::OkStatus();
}

}  // namespace xla

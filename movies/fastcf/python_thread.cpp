#include "python_thread.hpp"

namespace fastcf {

PythonThread::PythonThread()
{
    start_thread();
}

PythonThread::~PythonThread()
{
    end_thread();
}

void PythonThread::start_thread()
{
    if (_save != nullptr) return;

    _save = PyEval_SaveThread();
}

void PythonThread::end_thread()
{
    if (_save == nullptr) return;

    PyEval_RestoreThread(_save);
    _save = nullptr;
}

};

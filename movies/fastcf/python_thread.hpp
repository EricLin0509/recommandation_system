#pragma once

#include <Python.h>

namespace fastcf {

class PythonThread {
    public:
        PythonThread();
        ~PythonThread();

        void start_thread();
        void end_thread();

        PythonThread(const PythonThread&) = delete;
        PythonThread& operator=(const PythonThread&) = delete;
    private:
        PyThreadState* _save = nullptr;
};

};
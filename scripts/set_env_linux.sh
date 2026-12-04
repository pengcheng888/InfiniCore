#!/bin/bash

content='export INFINI_ROOT="$HOME/.infini"
export TVM_FFI_ROOT="/usr/local/lib/python3.10/dist-packages/tvm_ffi"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$TVM_FFI_ROOT/lib:$LD_LIBRARY_PATH"'

bashrc_file="$HOME/.bashrc"

if [ ! -f "$bashrc_file" ]; then
    echo "Creating $bashrc_file file"
    touch "$bashrc_file"
fi

if grep -q "export INFINI_ROOT=" "$bashrc_file"; then
    echo "INFINI_ROOT configuration already exists in $bashrc_file"
else
    echo "Adding configuration to $bashrc_file"
    echo "$content" >> "$bashrc_file"
    echo "Configuration added successfully"
fi

if ! grep -q "export TVM_FFI_ROOT=" "$bashrc_file"; then
    echo 'export TVM_FFI_ROOT="/usr/local/lib/python3.10/dist-packages/tvm_ffi"' >> "$bashrc_file"
    echo 'export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$TVM_FFI_ROOT/lib:$LD_LIBRARY_PATH"' >> "$bashrc_file"
fi

export INFINI_ROOT="$HOME/.infini"
export TVM_FFI_ROOT="/usr/local/lib/python3.10/dist-packages/tvm_ffi"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$TVM_FFI_ROOT/lib:$LD_LIBRARY_PATH"

echo "Done! INFINI_ROOT, TVM_FFI_ROOT and LD_LIBRARY_PATH have been set"

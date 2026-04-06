# CUDA Cholesky Sample

This repository contains a CUDA implementation of the Cholesky decomposition for MIMO (Multiple-Input Multiple-Output) systems.

## Compilation

To compile this code on a machine with `nvcc` (NVIDIA CUDA Compiler) installed, use the following command:

```bash
nvcc single_mimo_cholesky.cu -o single_mimo_cholesky -arch=sm_89 -O3 -use_fast_math --ptxas-options=-O3
```

### Compiler Flags Explained:
- `-arch=sm_89`: Targets Ada Lovelace architecture (e.g., RTX 40-series). Adjust this if your target GPU is different (e.g., `sm_80` for Ampere).
- `-O3`: Maximum compiler optimization.
- `-use_fast_math`: Enables faster (but slightly less precise) math operations.
- `--ptxas-options=-O3`: Maximum optimization for the PTX assembly code.

## Running

After successful compilation, execute the generated binary:

```bash
./single_mimo_cholesky
```

#!/bin/bash

# Compile if not present (simple check)
if [ ! -f hough_threads ]; then
    echo "Compiling..."
    ./run.sh > /dev/null 2>&1
fi

echo "========================================================"
echo "batch_run.sh: Running Hough Transform on generated inputs"
echo "========================================================"

for INPUT in images/input1.pgm images/input2.pgm images/input3.pgm images/input4.pgm; do
    if [ ! -f "$INPUT" ]; then
        echo "Skipping $INPUT (not found)"
        continue
    fi
    
    BASENAME=$(basename "$INPUT" .pgm)

    echo ""
    echo "Processing $INPUT..."
    
    # Run Threads
    ./hough_threads "$INPUT" "images/out_${BASENAME}_threads.pgm" 4 > /dev/null
    echo "  [Threads] Done -> images/out_${BASENAME}_threads.pgm"
    
    # Run MPI
    mpirun -np 4 ./hough_mpi "$INPUT" "images/out_${BASENAME}_mpi.pgm" > /dev/null
    echo "  [MPI]     Done -> images/out_${BASENAME}_mpi.pgm"
    
    # Run OpenCL
    ./hough_opencl "$INPUT" "images/out_${BASENAME}_opencl.pgm" > /dev/null
    echo "  [OpenCL]  Done -> images/out_${BASENAME}_opencl.pgm"

done

echo ""
echo "All done. Use 'python3 check_results_batch.py' to analyze (if you create it) or view the images."

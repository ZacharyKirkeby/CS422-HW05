# CS422-HW05

shoutout to the shittiest class ever

Main run command is `python3 runner.py --bin build/bench --max-exp 24 --mem-cap-gb 4`
plot generation based on the generated data is 'python3 plot.py'

Note: makefiles are finicky on windows so like... yeah
## AllGather
idk 
## Broadcast
Binary tree (pipelined in 64 KB segments) and binomial tree, in `broadcast/broadcast.c`. Both work for any rank count and any root.
## Test harness

`mpirun --oversubscribe -np 4 build/bench allgather ring 1024` validates if the c programs run
`python3 runner.py --bin build/bench` starts running the whole thing
`python3 runner.py --mem-cap-gb 4` prevents a wsl memory issue
`python3 runner.py --bin build/bench -c allgather --max-exp 24 --mem-cap-gb 4`

## Windows Notes

So since I hate myself sometimes I write C programs on windows. 


Install Microsoft MPI from https://www.microsoft.com/en-us/download/details.aspx?id=105289

```winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"```

Then `./build.bat` will work to build on windows



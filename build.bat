@echo off
if not exist build mkdir build
cl /nologo /O2 /W3 /std:c11 /I"%MSMPI_INC%\." bench.c allgather\allgather.c broadcast\broadcast.c /Fo:build\ /Fe:build\bench.exe /link "%MSMPI_LIB64%\msmpi.lib"
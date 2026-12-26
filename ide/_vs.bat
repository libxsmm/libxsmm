@ECHO OFF

SET MSBUILDDISABLENODEREUSE=1

SET VS_VERSION=2026
SET "VS_COMNTOOLS=%VS2026INSTALLDIR%\Common\Tools"

IF EXIST %ONEAPI_ROOT%setvars-vcvarsall.bat (
  CALL "%ONEAPI_ROOT%setvars-vcvarsall.bat"
  IF EXIST %ONEAPI_ROOT%setvars.bat (
    CALL "%ONEAPI_ROOT%setvars.bat"
  )
  GOTO START_VISUAL_STUDIO
)

:START_VISUAL_STUDIO
SET MPI_ROOT="%I_MPI_ROOT:-RT=%"

IF EXIST "%VS_COMNTOOLS%\..\IDE\devenv.exe" (
  START/B "" "%VS_COMNTOOLS%\..\IDE\devenv.exe" "%~d0%~p0_vs%VS_VERSION%.sln"
) ELSE (
  START/B "" "%~d0%~p0_vs%VS_VERSION%.sln"
)

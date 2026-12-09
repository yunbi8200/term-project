#include "console.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

void enableUtf8Console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
}

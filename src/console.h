#pragma once

// 윈도우 콘솔에서 한글(UTF-8) 출력이 깨지지 않게 설정한다.
// 다른 운영체제에서는 아무 일도 하지 않는다. 각 프로그램의 main 맨 앞에서 한 번 호출한다.
void enableUtf8Console();

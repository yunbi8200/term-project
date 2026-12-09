#pragma once

#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

struct Color {
    uint8_t r, g, b;
};

// RGB 픽셀 배열에 도형과 글자를 그리고, BMP 그림 또는 YUV 4:2:0 영상 프레임으로 저장한다.
// (2강 BMP 픽셀 조작과 YUV 실습의 응용. 외부 라이브러리 없이 표준 라이브러리만 사용)
// 좌표는 픽셀 단위이며 (0, 0)이 왼쪽 위다. 화면 밖에 그리는 부분은 무시한다.
class Canvas {
public:
    Canvas(int width, int height);  // YUV 4:2:0 때문에 가로·세로는 짝수여야 한다

    int width() const { return width_; }
    int height() const { return height_; }

    void fill(Color c);
    void setPixel(int x, int y, Color c);
    void fillRect(int x0, int y0, int x1, int y1, Color c);  // x0 <= x < x1, y0 <= y < y1
    void fillCircle(double cx, double cy, double radius, Color c);
    void drawRing(double cx, double cy, double radius, double thickness, Color c);
    void drawLine(double x0, double y0, double x1, double y1, double thickness, Color c);
    // 5x7 글꼴. 영어 대문자, 숫자, 공백과 + - . : / = % ( ) 만 그린다. scale배로 키운다.
    void drawText(int x, int y, const std::string& text, int scale, Color c);

    bool writeBmp(const std::string& path) const;  // 24비트 BMP
    // 한 프레임을 YUV 4:2:0(I420)으로 쓴다: Y 평면(가로×세로) → U 평면(1/4) → V 평면(1/4).
    // 색 변환은 BT.709 제한 범위(Y 16~235). U, V는 2×2 픽셀의 평균 색으로 계산한다.
    void writeYuv420(std::ostream& out) const;

private:
    int width_, height_;
    std::vector<uint8_t> rgb_;  // 픽셀마다 R, G, B 순서
};

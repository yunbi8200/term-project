#include "canvas.h"

#include <algorithm>
#include <cmath>
#include <fstream>

namespace {

// 5x7 글꼴: 글자마다 7줄, 한 줄은 아래 5비트(왼쪽이 최상위 비트)
struct Glyph {
    char ch;
    uint8_t rows[7];
};

constexpr Glyph kFont[] = {
    {'A', {0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001}},
    {'B', {0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110}},
    {'C', {0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110}},
    {'D', {0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110}},
    {'E', {0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111}},
    {'F', {0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000}},
    {'G', {0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111}},
    {'H', {0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001}},
    {'I', {0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110}},
    {'J', {0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100}},
    {'K', {0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001}},
    {'L', {0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111}},
    {'M', {0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001}},
    {'N', {0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001}},
    {'O', {0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110}},
    {'P', {0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000}},
    {'Q', {0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101}},
    {'R', {0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001}},
    {'S', {0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110}},
    {'T', {0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100}},
    {'U', {0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110}},
    {'V', {0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100}},
    {'W', {0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010}},
    {'X', {0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001}},
    {'Y', {0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100}},
    {'Z', {0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111}},
    {'0', {0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110}},
    {'1', {0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110}},
    {'2', {0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111}},
    {'3', {0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110}},
    {'4', {0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010}},
    {'5', {0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110}},
    {'6', {0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110}},
    {'7', {0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000}},
    {'8', {0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110}},
    {'9', {0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100}},
    {'+', {0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000}},
    {'-', {0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000}},
    {'.', {0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100}},
    {':', {0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000}},
    {'/', {0b00001, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b10000}},
    {'=', {0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000}},
    {'%', {0b11000, 0b11001, 0b00010, 0b00100, 0b01000, 0b10011, 0b00011}},
    {'(', {0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010}},
    {')', {0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000}},
};

constexpr int kGlyphWidth = 5;
constexpr int kGlyphHeight = 7;
constexpr int kGlyphAdvance = 6;  // 글자 폭 + 한 칸 띄움

const Glyph* findGlyph(char ch) {
    for (const Glyph& g : kFont)
        if (g.ch == ch) return &g;
    return nullptr;  // 공백과 글꼴에 없는 글자는 그리지 않는다
}

uint8_t clampByte(double v) { return static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L)); }

// BT.709 제한 범위 변환 (YUView의 기본 YUV 해석과 같은 방식)
uint8_t lumaOf(double r, double g, double b) { return clampByte(16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0); }
uint8_t cbOf(double r, double g, double b) { return clampByte(128.0 + 224.0 * (-0.1146 * r - 0.3854 * g + 0.5 * b) / 255.0); }
uint8_t crOf(double r, double g, double b) { return clampByte(128.0 + 224.0 * (0.5 * r - 0.4542 * g - 0.0458 * b) / 255.0); }

void writeLe(std::ofstream& out, uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) out.put(static_cast<char>((value >> (8 * i)) & 0xFF));
}

}  // namespace

Canvas::Canvas(int width, int height)
    : width_(width), height_(height), rgb_(static_cast<size_t>(width) * height * 3, 0) {}

void Canvas::fill(Color c) {
    for (size_t i = 0; i < rgb_.size(); i += 3) {
        rgb_[i] = c.r;
        rgb_[i + 1] = c.g;
        rgb_[i + 2] = c.b;
    }
}

void Canvas::setPixel(int x, int y, Color c) {
    if (x < 0 || y < 0 || x >= width_ || y >= height_) return;
    const size_t i = (static_cast<size_t>(y) * width_ + x) * 3;
    rgb_[i] = c.r;
    rgb_[i + 1] = c.g;
    rgb_[i + 2] = c.b;
}

void Canvas::fillRect(int x0, int y0, int x1, int y1, Color c) {
    for (int y = std::max(y0, 0); y < std::min(y1, height_); ++y)
        for (int x = std::max(x0, 0); x < std::min(x1, width_); ++x) setPixel(x, y, c);
}

void Canvas::fillCircle(double cx, double cy, double radius, Color c) {
    const int x0 = static_cast<int>(std::floor(cx - radius));
    const int x1 = static_cast<int>(std::ceil(cx + radius));
    const int y0 = static_cast<int>(std::floor(cy - radius));
    const int y1 = static_cast<int>(std::ceil(cy + radius));
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x)
            if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= radius * radius) setPixel(x, y, c);
}

void Canvas::drawRing(double cx, double cy, double radius, double thickness, Color c) {
    const double outer = radius + thickness / 2.0;
    const double inner = std::max(0.0, radius - thickness / 2.0);
    const int x0 = static_cast<int>(std::floor(cx - outer));
    const int x1 = static_cast<int>(std::ceil(cx + outer));
    const int y0 = static_cast<int>(std::floor(cy - outer));
    const int y1 = static_cast<int>(std::ceil(cy + outer));
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            const double d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
            if (d2 <= outer * outer && d2 >= inner * inner) setPixel(x, y, c);
        }
}

void Canvas::drawLine(double x0, double y0, double x1, double y1, double thickness, Color c) {
    // 선 위를 반 픽셀 간격으로 따라가며 작은 원을 찍는다.
    const double length = std::hypot(x1 - x0, y1 - y0);
    const int steps = std::max(1, static_cast<int>(std::ceil(length * 2.0)));
    for (int i = 0; i <= steps; ++i) {
        const double u = static_cast<double>(i) / steps;
        fillCircle(x0 + u * (x1 - x0), y0 + u * (y1 - y0), thickness / 2.0, c);
    }
}

void Canvas::drawText(int x, int y, const std::string& text, int scale, Color c) {
    for (size_t k = 0; k < text.size(); ++k) {
        const Glyph* g = findGlyph(text[k]);
        if (g == nullptr) continue;
        const int left = x + static_cast<int>(k) * kGlyphAdvance * scale;
        for (int row = 0; row < kGlyphHeight; ++row)
            for (int col = 0; col < kGlyphWidth; ++col)
                if (g->rows[row] & (1 << (kGlyphWidth - 1 - col)))
                    fillRect(left + col * scale, y + row * scale, left + (col + 1) * scale, y + (row + 1) * scale, c);
    }
}

bool Canvas::writeBmp(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const uint32_t rowBytes = (static_cast<uint32_t>(width_) * 3 + 3) / 4 * 4;  // 한 줄은 4바이트 배수
    const uint32_t imageBytes = rowBytes * static_cast<uint32_t>(height_);
    constexpr uint32_t kHeaderBytes = 14 + 40;

    // 파일 헤더 (14바이트)
    out.put('B');
    out.put('M');
    writeLe(out, kHeaderBytes + imageBytes, 4);
    writeLe(out, 0, 4);
    writeLe(out, kHeaderBytes, 4);
    // 정보 헤더 (40바이트)
    writeLe(out, 40, 4);
    writeLe(out, static_cast<uint32_t>(width_), 4);
    writeLe(out, static_cast<uint32_t>(height_), 4);
    writeLe(out, 1, 2);   // 평면 수
    writeLe(out, 24, 2);  // 픽셀당 비트
    writeLe(out, 0, 4);   // 압축 없음
    writeLe(out, imageBytes, 4);
    writeLe(out, 2835, 4);  // 가로 해상도 (72 dpi)
    writeLe(out, 2835, 4);  // 세로 해상도
    writeLe(out, 0, 4);
    writeLe(out, 0, 4);

    // 픽셀: 아래 줄부터, 픽셀마다 B, G, R 순서
    std::vector<char> row(rowBytes, 0);
    for (int y = height_ - 1; y >= 0; --y) {
        for (int x = 0; x < width_; ++x) {
            const size_t i = (static_cast<size_t>(y) * width_ + x) * 3;
            row[static_cast<size_t>(x) * 3] = static_cast<char>(rgb_[i + 2]);
            row[static_cast<size_t>(x) * 3 + 1] = static_cast<char>(rgb_[i + 1]);
            row[static_cast<size_t>(x) * 3 + 2] = static_cast<char>(rgb_[i]);
        }
        out.write(row.data(), rowBytes);
    }
    return static_cast<bool>(out);
}

void Canvas::writeYuv420(std::ostream& out) const {
    std::vector<uint8_t> yPlane(static_cast<size_t>(width_) * height_);
    std::vector<uint8_t> uPlane(static_cast<size_t>(width_ / 2) * (height_ / 2));
    std::vector<uint8_t> vPlane(uPlane.size());

    for (int y = 0; y < height_; ++y)
        for (int x = 0; x < width_; ++x) {
            const size_t i = (static_cast<size_t>(y) * width_ + x) * 3;
            yPlane[static_cast<size_t>(y) * width_ + x] = lumaOf(rgb_[i], rgb_[i + 1], rgb_[i + 2]);
        }

    // 색차는 2×2 픽셀이 하나를 같이 쓴다.
    for (int y = 0; y < height_ / 2; ++y)
        for (int x = 0; x < width_ / 2; ++x) {
            double r = 0.0, g = 0.0, b = 0.0;
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const size_t i = (static_cast<size_t>(2 * y + dy) * width_ + (2 * x + dx)) * 3;
                    r += rgb_[i];
                    g += rgb_[i + 1];
                    b += rgb_[i + 2];
                }
            const size_t j = static_cast<size_t>(y) * (width_ / 2) + x;
            uPlane[j] = cbOf(r / 4.0, g / 4.0, b / 4.0);
            vPlane[j] = crOf(r / 4.0, g / 4.0, b / 4.0);
        }

    out.write(reinterpret_cast<const char*>(yPlane.data()), static_cast<std::streamsize>(yPlane.size()));
    out.write(reinterpret_cast<const char*>(uPlane.data()), static_cast<std::streamsize>(uPlane.size()));
    out.write(reinterpret_cast<const char*>(vPlane.data()), static_cast<std::streamsize>(vPlane.size()));
}

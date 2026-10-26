// Tác giả: Nhóm 17 TriCore (kiểm thử tích hợp và hồi quy; hỗ trợ bởi AI).
// Tham khảo: Giao diện dự án và các phép biến đổi kiểm thử độc lập.
// Kiểm thử hồi quy: ảnh không có đặc trưng phải báo lỗi thay vì tạo ra ảnh hòa trộn đồng nhất.
// Đồng thời kiểm tra đơn vị đánh giá với phép tịnh tiến 3-4-5 đã biết độc lập.
#include "versions.h"
#include "eval_homography.h"
#include "v0_stages.h"
#include <limits>
#include <cassert>
#include <iostream>
using namespace tricore;
int main() {
    Image a(64,64,3), b(64,64,3), output(4,4,3);
    Params p; StageTimes t;
    assert(!run_v0(a,b,output,p,t));
    assert(output.empty() && t.stage6_warp_blend_ms == 0);
    Homography bad;
    bad.h[8] = 0;
    assert(!warp_and_blend(a,b,bad,output,p) && output.empty());
    bad = Homography::identity(); bad.h[2] = 1e8;
    assert(!warp_and_blend(a,b,bad,output,p) && output.empty());
    bad = Homography::identity(); bad.h[0] = std::numeric_limits<double>::quiet_NaN();
    assert(!warp_and_blend(a,b,bad,output,p) && output.empty());
    bad = Homography::identity(); bad.h[6] = -0.1;
    assert(!warp_and_blend(a,b,bad,output,p) && output.empty());
    Homography good;
    assert(warp_and_blend(a,b,good,output,p) && output.width==64 && output.height==64);
    // Lấy mẫu nghịch đảo hình trụ kiểm chứng theo tia giải tích độc lập.
    Image ramp(101,61,3);
    for (int y=0;y<61;++y) for (int x=0;x<101;++x) {
        ramp.at(x,y,0)=static_cast<uint8_t>(2*x);
        ramp.at(x,y,1)=static_cast<uint8_t>(3*y);
    }
    p.cylindrical=true; p.focal_px=50;
    assert(warp_and_blend(ramp,ramp,good,output,p));
    assert(output.width==81 && output.height==61);
    assert(output.at(40,30,0)==100 && output.at(40,30,1)==90);
    const double ray_x=50+50*std::tan(0.2);
    const double ray_y=30+5/std::cos(0.2);
    assert(std::abs(output.at(50,35,0)-2*ray_x)<1);
    assert(std::abs(output.at(50,35,1)-3*ray_y)<1);
    // Dấu vết cong: các góc bị trống; điểm giữa trên cùng phải nằm trong biên.
    assert(output.at(0,0,0)==0 && output.at(40,0,0)==100);
    Image black(101,61,3), white(101,61,3);
    std::fill(white.data.begin(),white.data.end(),100);
    assert(warp_and_blend(black,white,good,output,p));
    assert(output.at(40,30,0)==50); // Màu đen là nội dung ảnh, không phải mặt nạ hợp lệ
    assert(!warp_and_blend(a,b,bad,output,p) && output.empty());
    p.focal_px=-1;
    assert(!warp_and_blend(a,b,good,output,p) && output.empty());
    p.focal_px=std::numeric_limits<double>::infinity();
    assert(!warp_and_blend(a,b,good,output,p) && output.empty());
    p=Params{};
    // Kiểm tra hình học tổng hợp độc lập: ảnh gốc rộng 128, cắt 96,
    // offset cắt = 32; phép tịnh tiến forward warp (5,-3) cho GT (27,3).
    Image source(128,64,3), cropA, cropB;
    for (int y=0;y<64;++y) for(int x=0;x<128;++x)
        for(int c=0;c<3;++c) source.at(x,y,c)=static_cast<uint8_t>(x+y);
    Homography warp, gt;
    warp.h[2]=5; warp.h[5]=-3;
    assert(make_synthetic_pair(source,warp,cropA,cropB,gt));
    assert(cropA.width==96 && cropB.width==96);
    assert(std::abs(gt.h[2]-27)<1e-9 && std::abs(gt.h[5]-3)<1e-9);
    assert(cropB.at(20,20,0)==source.at(47,23,0));
    assert(cropA.at(20,20,0)==source.at(20,20,0));
    Homography identity, shift;
    shift.h[2] = 3; shift.h[5] = 4;
    auto eval = evaluate_homography(identity, shift, 1280, 720);
    assert(eval.success);
    assert(std::abs(eval.mean_corner_error_px - 5) < 1e-9);
    assert(std::abs(eval.max_corner_error_px - 5) < 1e-9);
    assert(std::abs(eval.mean_grid_error_px - 5) < 1e-9);
    std::cout << "PASS pipeline/Stage6 failures, cylindrical rays/bounds/black pixels, crop+warp ground truth and evaluation\n";
}

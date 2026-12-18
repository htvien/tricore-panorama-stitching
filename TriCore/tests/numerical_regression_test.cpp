// Tác giả: Nhóm 17 TriCore; Kiểm thử hồi quy hỗ trợ bởi AI.
// Tham khảo: Chuẩn BT.601, định nghĩa phân phối Gauss và các phép biến đổi được xây dựng độc lập.
#include "versions.h"
#include "v0_stages.h"
#include "eval_homography.h"
#include <cassert>
#include <iostream>
#include <limits>

using namespace tricore;

static void gaussian_reference_test() {
    Image input(9,7,1), actual;
    for(int y=0;y<7;++y) for(int x=0;x<9;++x)
        input.at(x,y)=static_cast<uint8_t>((37*x+19*y+11*x*y)%256);
    gaussian_blur(input,actual,1.0f,2);
    // Phép tích chập 2D trực tiếp độc lập, không dùng lại hai lượt quét 1D trong mã nguồn chính.
    for(int y=0;y<7;++y) for(int x=0;x<9;++x) {
        double sum=0,weight_sum=0;
        for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx) {
            const double weight=std::exp(-(dx*dx+dy*dy)/2.0);
            const int sx=std::max(0,std::min(8,x+dx)), sy=std::max(0,std::min(6,y+dy));
            sum+=weight*input.at(sx,sy); weight_sum+=weight;
        }
        assert(std::abs(int(actual.at(x,y))-std::lround(sum/weight_sum))<=1);
    }
    std::fill(input.data.begin(),input.data.end(),137);
    gaussian_blur(input,actual,1.0f,2);
    for(auto pixel:actual.data) assert(pixel==137);
}

static void homography_test() {
    Homography identity, zero;
    for(double& v:zero.h) v=0;
    auto invalid=evaluate_homography(zero,zero,64,64);
    assert(!invalid.success && std::isinf(invalid.mean_grid_error_px));
    Homography singular=identity; singular.h[4]=0;
    Homography nan=identity; nan.h[0]=std::numeric_limits<double>::quiet_NaN();
    Homography infinite=identity; infinite.h[3]=std::numeric_limits<double>::infinity();
    Homography horizon=identity; horizon.h[6]=-0.1;
    for(const auto& bad:{zero,singular,nan,infinite,horizon}) {
        assert(!evaluate_homography(bad,identity,64,64).success);
        assert(!evaluate_homography(identity,bad,64,64).success);
    }
    assert(!evaluate_homography(identity,identity,0,64).success);
    Image a(8,8,3), b(4,4,3), out;
    for(int y=0;y<8;++y) for(int x=0;x<8;++x) for(int c=0;c<3;++c)
        a.at(x,y,c)=static_cast<uint8_t>(x+3*y+c);
    std::fill(b.data.begin(),b.data.end(),200);
    Params params;
    Image reference;
    assert(warp_and_blend(a,b,identity,reference,params));
    for(double scale:{1e-300,1e-100,1e-4,1.0,1e4,1e100,1e300,-1e-300,-1e100}) {
        Homography h=identity, inverse;
        for(double& v:h.h) v*=scale;
        assert(h.inverse(inverse));
        double x=0,y=0; assert(h.project_checked(3,4,x,y) && x==3 && y==4);
        const auto eval=evaluate_homography(h,identity,64,64);
        assert(eval.success && eval.max_corner_error_px<1e-10);
        assert(warp_and_blend(a,b,h,out,params));
        assert(out.width==reference.width && out.height==reference.height && out.data==reference.data);
    }
    Homography projective;
    projective.h[0]=1.02; projective.h[1]=0.01; projective.h[2]=4;
    projective.h[3]=-0.02; projective.h[4]=0.98; projective.h[5]=-3;
    projective.h[6]=1e-4; projective.h[7]=-2e-4;
    for(double scale:{1e-100,1e100,-1e-100,-1e100}) {
        Homography scaled=projective;
        for(double& v:scaled.h) v*=scale;
        const auto eval=evaluate_homography(scaled,projective,64,64);
        assert(eval.success && eval.max_corner_error_px<1e-10);
    }
    double px=1,py=2;
    assert(!zero.project_checked(3,4,px,py));
    zero.apply(3,4,px,py); assert(std::isnan(px) && std::isnan(py));
    Homography translation; translation.h[2]=1e5; translation.h[5]=-1e5;
    assert(translation.inverse(translation)); // Nghịch đảo in-place phải dùng đúng hệ số ban đầu.
    assert(std::abs(translation.h[2]+1e5)<1e-8 && std::abs(translation.h[5]-1e5)<1e-8);
}

static void failure_and_blending_test() {
    Image a(8,8,3), b(4,4,3), output;
    std::fill(b.data.begin(),b.data.end(),200);
    Homography h; Params params;
    assert(warp_and_blend(a,b,h,output,params) && output.at(2,2,0)==80);
    params.blend_mode=1;
    assert(warp_and_blend(a,b,h,output,params) && output.at(2,2,0)==100);
    assert(output.at(6,6,0)==0); // Vùng chỉ thuộc ảnh A không bị giảm một nửa độ sáng.
    params.blend_mode=2;
    assert(!warp_and_blend(a,b,h,output,params) && output.empty());
    for(int order=0;order<2;++order) {
        output=Image(4,4,3); StageTimes times; times.total_ms=42; times.stage1_gray_blur_ms=9;
        Image empty;
        assert(!run_v0(order?a:empty,order?empty:b,output,params,times));
        assert(output.empty() && times.total_ms==0 && times.stage1_gray_blur_ms==0);
    }
}

static void keypoint_test() {
    Image board(64,64,1);
    for(int y=0;y<64;++y) for(int x=0;x<64;++x)
        board.at(x,y)=((x/8+y/8)%2)?20:230;
    Image blur; gaussian_blur(board,blur,1,2);
    Params p; p.max_keypoints=200;
    std::vector<Keypoint> all,again,top;
    detect_keypoints(blur,all,p); detect_keypoints(blur,again,p);
    assert(all.size()>5 && again.size()==all.size());
    // Công thức Harris vô hướng trực tiếp tại một điểm với cửa sổ ma trận cấu trúc 2D.
    // Không tái sử dụng bộ đệm gradient/tensor trong mã nguồn chính.
    auto response_at=[&](int x,int y) {
        const int smooth[3]={1,2,1}, derivative[3]={-1,0,1};
        double xx=0,yy=0,xy=0;
        for(int v=-1;v<=1;++v) for(int u=-1;u<=1;++u) {
            double gx=0,gy=0;
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                const double value=blur.at(x+u+dx,y+v+dy);
                gx+=derivative[dx+1]*smooth[dy+1]*value;
                gy+=smooth[dx+1]*derivative[dy+1]*value;
            }
            const double w=smooth[u+1]*smooth[v+1]/16.0;
            xx+=w*gx*gx; yy+=w*gy*gy; xy+=w*gx*gy;
        }
        return xx*yy-xy*xy-p.harris_k*(xx+yy)*(xx+yy);
    };
    for(size_t i=0;i<all.size();++i) {
        assert(all[i].x==again[i].x && all[i].y==again[i].y && all[i].response==again[i].response);
        assert(all[i].x>=15 && all[i].y>=15 && all[i].x<49 && all[i].y<49);
        const int x=static_cast<int>(all[i].x), y=static_cast<int>(all[i].y);
        const double response=response_at(x,y);
        const double tolerance=1e-5*std::max(1.0,std::abs(response));
        assert(std::abs(response-all[i].response)<=tolerance);
        for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx)
            assert(response_at(x+dx,y+dy)<=response+tolerance);
        if(i) assert(all[i-1].response>=all[i].response);
        if(i && all[i-1].response==all[i].response)
            assert(all[i-1].y<all[i].y || (all[i-1].y==all[i].y && all[i-1].x<all[i].x));
    }
    p.max_keypoints=5; detect_keypoints(blur,top,p); assert(top.size()==5);
    for(size_t i=0;i<5;++i) assert(top[i].x==all[i].x && top[i].y==all[i].y);
    std::fill(board.data.begin(),board.data.end(),100);
    detect_keypoints(board,top,p); assert(top.empty());
    p.max_keypoints=0; detect_keypoints(blur,top,p); assert(top.empty());
}

static void brief_reference_test() {
    Image ramp(64,64,1);
    for(int y=0;y<64;++y) for(int x=0;x<64;++x) ramp.at(x,y)=static_cast<uint8_t>(x+2*y);
    Params p;
    std::vector<Keypoint> points{{31,31},{32,32}};
    std::vector<Descriptor> descriptors;
    compute_descriptors(ramp,points,descriptors,p);
    // Các từ chuẩn (golden words) được tính từ seed lấy mẫu quy định và hàm độ sáng giải tích x+2*y,
    // hoàn toàn độc lập với mã đóng gói descriptor hay truy cập bộ nhớ Image.
    const uint64_t expected[4]={0x161dc6f6b1739067ULL,0xc73b675f87693e53ULL,
                               0x3557cf0a3b776be4ULL,0xe1562f174c1153baULL};
    assert(descriptors.size()==2);
    for(const auto& d:descriptors) for(int i=0;i<4;++i) assert(d.words[i]==expected[i]);
    for(auto& v:ramp.data) v=static_cast<uint8_t>(v+10);
    compute_descriptors(ramp,points,descriptors,p);
    for(const auto& d:descriptors) for(int i=0;i<4;++i) assert(d.words[i]==expected[i]);
    std::fill(ramp.data.begin(),ramp.data.end(),77);
    compute_descriptors(ramp,points,descriptors,p);
    for(const auto& d:descriptors) for(auto word:d.words) assert(word==0);
    Image colors(3,1,3), gray;
    colors.at(0,0,0)=255; colors.at(1,0,1)=255; colors.at(2,0,2)=255;
    to_gray(colors,gray);
    assert(gray.at(0,0)==76 && gray.at(1,0)==150 && gray.at(2,0)==29);
}

int main() {
    gaussian_reference_test(); homography_test(); failure_and_blending_test(); keypoint_test(); brief_reference_test();
    std::cout<<"PASS numerical regression: grayscale, direct Gaussian, BRIEF golden bits, invalid/scaled H, blend modes, stale state, deterministic Top-K/NMS\n";
}


#include <iostream>
#include <fstream>
#include <vector>
#include <set>
#include <random>
#include "ParticleMethod.h"
#include <ParticleSystem2D.h>
#include <corecrt_math_defines.h>
#include <common/MarchingSquares.h>
#include <common/Precisions.h>
#include <common/SPHKernel.cuh>
#include <unordered_set>
#include <omp.h>
#include <common/Foundation.cuh>
#include <nanoflann/nanoflann.hpp>
#include "triangle.h"
#include <map>

namespace nanoflann
{
    template <typename T>
    struct PointCloud
    {
        struct Point
        {
            T  x, y, z;
        };

        std::vector<Point>  pts;

        // Must return the number of data points
        inline size_t kdtree_get_point_count() const { return pts.size(); }

        // Returns the dim'th component of the idx'th point in the class:
        // Since this is inlined and the "dim" argument is typically an immediate value, the
        //  "if/else's" are actually solved at compile time.
        inline T kdtree_get_pt(const size_t idx, const size_t dim) const
        {
            if (dim == 0) return pts[idx].x;
            else if (dim == 1) return pts[idx].y;
            else return pts[idx].z;
        }

        // Optional bounding-box computation: return false to default to a standard bbox computation loop.
        //   Return true if the BBOX was already computed by the class and returned in "bb" so it can be avoided to redo it again.
        //   Look at bb.size() to find out the expected dimensionality (e.g. 2 or 3 for point clouds)
        template <class BBOX>
        bool kdtree_get_bbox(BBOX& /* bb */) const { return false; }

    };
}

namespace sk
{
    ParticleMethod::ParticleMethod()
    {
      
    }

    ParticleMethod::~ParticleMethod()
    {
    }

    //设置参数
    void ParticleMethod::SetSimulationParameters()
    {
        m_simulation_type = 1; 
        m_constant_density = 10000.0; 
        m_particle_mass = 1.0; 
        m_max_size = 0.006; 
        m_min_size = m_max_size * 0.100; 
        m_bgrid_cell_size = m_max_size * 0.5;
        m_growth_rate = 1.05; 
        m_adaptive_angle = 0.17452;
        m_D = 0.00005;
    }

    void ParticleMethod::SetDebugMode(bool is_debug_mode, const std::string& debug_path)
    {
        is_debug_mode = is_debug_mode;
        m_debug_path = debug_path;
    }

    void ParticleMethod::ReadModelData(const std::string& file_path)
    {
        std::string type = file_path.substr(file_path.find_last_of(".") + 1);
        if (type != "dat")
        {
            std::cout << "Error: file type is not x" << std::endl;
            return;
        }
        std::ifstream ifs(file_path, std::ios::in);
        if (!ifs.is_open())
        {
            std::cout << "Error: file open failed" << std::endl;
            return;
        }

        int num_points;
        ifs >> num_points;
        m_2d_geometry.resize(num_points);
        int count = 0;
        while (count < num_points)
        {
            cfloat x, y, z;
            ifs >> x >> y >> z;
            m_2d_geometry[count++] = cvector2d({ x, y });
        }
        ifs.close();
        cfloat dis = (m_2d_geometry[0] - m_2d_geometry[m_2d_geometry.size() - 1]).norm();

        //保证几何封闭
        if (dis > 1e-6)
        {
            m_2d_geometry.emplace_back(m_2d_geometry[0]);
        }
    }

    // 计算两个向量的夹角（弧度）
    cfloat ParticleMethod::AngleBetween(const cvector2d& p1, const cvector2d& p2, const cvector2d& p3)
    {
        // 向量p1->p2
        cvector2d p1_p2 = p1 - p2;
        // 向量p2->p3
        cvector2d p2_p3 = p3 - p2;
        // 计算点积和模长
        cfloat dot = p1_p2.dot(p2_p3);
        cfloat mag1 = p1_p2.norm();
        cfloat mag2 = p2_p3.norm();
        // 返回夹角（弧度）
        cfloat angle = std::min(dot / (mag1 * mag2), cfloat(1.0));
        angle = std::max(angle, cfloat(-1.0));
        angle = std::min(angle, cfloat(1.0));
        return std::acos(angle);
    }

   

    void ParticleMethod::RemoveDuplicatePoints(std::vector<cvector2d>& points0, std::vector<cvector2d>& points1)
    {
        // 自定义哈希函数
        struct PairHash {
            size_t operator()(const cvector2d& p) const {
                return std::hash<cfloat>()(round(p.x() / GEO_ERROR)) ^ std::hash<cfloat>()(round(p.y() / GEO_ERROR));
            }
        };

        // 自定义比较函数
        struct PairEqual {
            bool operator()(const cvector2d& p1, const cvector2d& p2) const {
                return fabs(p1.x() - p2.x()) < GEO_ERROR && fabs(p1.y() - p2.y()) < GEO_ERROR;
            }
        };

        std::unordered_set<cvector2d, PairHash, PairEqual> pointSet;
        // 将第一个点集插入哈希集合
        for (const auto& point : points0) {
            pointSet.insert(point);
        }

        // 检查第二个点集是否有相同点
        for (int i = points1.size() - 1; i >= 0; --i)
        {
            if (pointSet.find(points1[i]) != pointSet.end())
            {
                points1.erase(points1.begin() + i);
            }
        }
    }

    //计算曲线曲率
    void ParticleMethod::CalculateCurveCurvature_v2()
    {
        // 计算非均匀一阶导数
        auto computeFirstDerivative = [](const std::vector<cfloat>& x, const std::vector<cfloat>& y) {
            int n = x.size();
            std::vector<cfloat> dy_dx(n, 0.0);

            for (int i = 1; i < n - 1; ++i) {
                cfloat h1 = x[i] - x[i - 1];
                cfloat h2 = x[i + 1] - x[i];
                dy_dx[i] = ((-h2 / (h1 * (h1 + h2))) * y[i - 1] +
                    ((h2 - h1) / (h1 * h2)) * y[i] +
                    (h1 / (h2 * (h1 + h2))) * y[i + 1]);
            }

            // 端点使用前向/后向差分
            dy_dx[0] = (y[1] - y[0]) / (x[1] - x[0]);
            dy_dx[n - 1] = (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]);

            return dy_dx;
            };

        auto computeSecondDerivative = [](const std::vector<cfloat>& x, const std::vector<cfloat>& y) {
            int n = x.size();
            std::vector<cfloat> d2y_dx2(n, 0.0);

            for (int i = 1; i < n - 1; ++i) {
                cfloat h1 = x[i] - x[i - 1];
                cfloat h2 = x[i + 1] - x[i];
                d2y_dx2[i] = (2 * (y[i - 1] / (h1 * (h1 + h2)) -
                    y[i] * (1 / (h1 * h2) + 1 / (h2 * h1)) +
                    y[i + 1] / (h2 * (h1 + h2))));
            }

            // 端点的二阶导数设为 0
            d2y_dx2[0] = 0.0;
            d2y_dx2[n - 1] = 0.0;

            return d2y_dx2;
            };

        // 计算曲率
        auto computeCurvature = [&computeFirstDerivative, &computeSecondDerivative](const std::vector<cfloat>& x, const std::vector<cfloat>& y) {
            int n = x.size();
            std::vector<cfloat> curvature(n, 0.0);

            std::vector<cfloat> x_prime = computeFirstDerivative(x, x);
            std::vector<cfloat> y_prime = computeFirstDerivative(x, y);
            std::vector<cfloat> x_double_prime = computeSecondDerivative(x, x);
            std::vector<cfloat> y_double_prime = computeSecondDerivative(x, y);

            for (int i = 0; i < n; ++i) {
                cfloat denominator = std::pow(x_prime[i] * x_prime[i] + y_prime[i] * y_prime[i], 1.5);
                if (denominator != 0) {
                    curvature[i] = (x_prime[i] * y_double_prime[i] - y_prime[i] * x_double_prime[i]) / denominator;
                }
                else {
                    curvature[i] = 0.0; // 避免除零错误
                }
            }

            return curvature;
            };
        std::vector<cfloat>xs(m_2d_geometry.size(), 0.0);
        std::vector<cfloat>ys(m_2d_geometry.size(), 0.0);
        for (size_t i = 0; i < m_2d_geometry.size(); ++i)
        {
            xs[i] = m_2d_geometry[i].x();
            ys[i] = m_2d_geometry[i].y();
        }
        m_2d_curvatures = computeCurvature(xs, ys);
    }

    void ParticleMethod::CalculateCurveCurvature()
    {
        m_2d_feature_points.clear();

        // 计算两点之间的距离
        auto distance = [](const cvector2d& p1, const cvector2d& p2) {
            return (p1 - p2).norm();
            };

        //为了保证封闭，首尾端点重复,暂时先去掉尾点
        m_2d_geometry.pop_back();
        size_t n = m_2d_geometry.size();
        m_2d_curvatures.clear();
        m_2d_curvatures.resize(n);
        if (n < 3) {
            // 曲率定义需要至少3个点
            throw std::invalid_argument("At least 3 points are required to calculate curvature.");
        }
        m_2d_feature_flags.clear();
        m_2d_feature_flags.resize(n, false);
        for (size_t i = 0; i < n; ++i)
        {
            cvector2d p1 = m_2d_geometry[(i + n - 1) % n];
            cvector2d p2 = m_2d_geometry[i];
            cvector2d p3 = m_2d_geometry[(i + 1) % n];
            cfloat d1 = (p1 - p2).norm();
            cfloat d2 = (p2 - p3).norm();
            cfloat angle = AngleBetween(p1, p2, p3);
            if (angle < GEO_ANGLE)
            {
                m_2d_feature_points.emplace_back(p2);
                m_2d_feature_flags[i] = true;
            }
            else if (angle >= (M_PI - m_adaptive_angle))
            {
                m_2d_curvatures[i] = 0.0000001;
                continue;
            }
            cfloat avgLength = (d1 + d2) / 2.0;
            cfloat curvature = (M_PI - angle) / avgLength;
            m_2d_curvatures[i] = curvature;
        }
        //添加尾点数据
        m_2d_curvatures.emplace_back(m_2d_curvatures[0]);
        m_2d_geometry.emplace_back(m_2d_geometry[0]);
        m_2d_feature_flags.emplace_back(m_2d_feature_flags[0]);

        
    }

    void ParticleMethod::Relaxation()
    {
        m_2d_particles.clear();
        m_2d_particles.reserve(m_particle_num);
        m_2d_particles.insert(m_2d_particles.end(), m_2d_indomain_particles.begin(), m_2d_indomain_particles.end());
        m_2d_particles.insert(m_2d_particles.end(), m_2d_boundary_particles.begin(), m_2d_boundary_particles.end());

        std::array<unsigned, 2> bgrid_size = { m_bgrid_size.x(), m_bgrid_size.y() };
        std::array<cfloat, 2> model_size = { m_box_model[1], m_box_model[3] };
        std::shared_ptr<SPHSystem2D> sph = std::make_shared<SPHSystem2D>();
        sph->init_particels(m_2d_boundary_particles, m_2d_indomain_particles, m_2d_feature_points);
        sph->init_param(m_max_size, m_particle_num, m_constant_density, m_boundary_particle_num, m_max_iteration_num,
            bgrid_size,
            m_bgrid_cell_size,
            model_size
        );

        sph->set_bgrid(m_2d_background_grid, m_bgrid_cell_flag);
        sph->set_boundary(m_2d_geometry);

        {
            std::cout << "Using CPU to generate triangle mesh..." << std::endl;
            sph->relaxation_2dt_cpu();
        }
        
        m_2d_particle_refined.clear();
        m_2d_particle_refined.resize(m_particle_num);
        for (int i = 0; i < m_particle_num; ++i)
        {
            m_2d_particle_refined[i] = cvector2d({ sph->hMem[i].pos.x, sph->hMem[i].pos.y });
        }
        
    }

    void ParticleMethod::NormalizeDomain()
    {
        if (m_2d_geometry.empty()) return;

        // 1. 找到点集的 x 和 y 方向的最小值
        cfloat minX = m_2d_geometry[0].x();
        cfloat minY = m_2d_geometry[0].y();
        for (const auto& point : m_2d_geometry)
        {
            minX = std::min(minX, point.x());
            minY = std::min(minY, point.y());
        }

        // 2. 平移点集，使最小点移到原点
        for (auto& point : m_2d_geometry)
        {
            point.x() -= minX;
            point.y() -= minY;
        }

        // 3. 计算平移后点集的最大边界值
        cfloat maxCoord = 0;
        for (const auto& point : m_2d_geometry)
        {
            maxCoord = std::max(maxCoord, std::max(point.x(), point.y()));
        }

        // 4. 归一化，将所有坐标缩放到 [0, 1]
        for (auto& point : m_2d_geometry)
        {
            point.x() = point.x() / maxCoord;
            point.y() = point.y() / maxCoord;
        }

        //5. 将点集原点平移到（0.1，0.1）位置
        for (auto& point : m_2d_geometry)
        {
            point.x() += (m_bgrid_cell_size * 3.0);
            point.y() += (m_bgrid_cell_size * 3.0);
        }

       

        //计算包围盒
        CalculateModelBox();
      
    }


    






    //等边三角形面积计算
    cfloat ParticleMethod::CalculateTriangleArea(cfloat side)
    {
        return (std::sqrt(3) / 4) * side * side;
    }


    //计算模型包围盒
    void ParticleMethod::CalculateModelBox()
    {
        m_box_model[0] = std::numeric_limits<cfloat>::max();
        m_box_model[1] = -std::numeric_limits<cfloat>::max();
        m_box_model[2] = std::numeric_limits<cfloat>::max();
        m_box_model[3] = -std::numeric_limits<cfloat>::max();
        for (const auto& point : m_2d_geometry)
        {
            m_box_model[0] = std::min(m_box_model[0], point.x());
            m_box_model[1] = std::max(m_box_model[1], point.x());
            m_box_model[2] = std::min(m_box_model[2], point.y());
            m_box_model[3] = std::max(m_box_model[3], point.y());
        }
    }

    void ParticleMethod::CalculateDensity()
    {
        m_constant_density = 0.3 / (m_max_size * m_max_size);
    }

    bool ParticleMethod::Generate2DBgGrid()
    {
        cfloat box_x_max = m_box_model[1];
        cfloat box_y_max = m_box_model[3];

        // 确保网格覆盖整个包围盒，并留有余量
        unsigned grid_x_num = (unsigned)(box_x_max / m_bgrid_cell_size) + 5;
        unsigned grid_y_num = (unsigned)(box_y_max / m_bgrid_cell_size) + 5;
        m_bgrid_size = sk::cvector2ui(grid_x_num, grid_y_num);

        // 重新分配内存前先释放（防止内存泄漏，如果不是智能指针）
        if (m_2d_background_grid) free(m_2d_background_grid);
        m_2d_background_grid = (BGrid2D*)malloc(sizeof(BGrid2D) * grid_x_num * grid_y_num);

        // 1. 使用 MarchingSquares 生成初始的 SDF 和 Flag
        // 注意：MarchingSquares 通常只处理 m_2d_geometry (外环)
        sk::MarchingSquares ms;
        ms.set_params(grid_x_num, grid_y_num, m_bgrid_cell_size, m_2d_geometry);
        ms.perform();
        ms.calc_sdf(m_2d_background_grid);
        m_bgrid_cell_flag = ms.get_cell_flag(); // 获取初始标记 (1=内, -1=外, 0=边界附近)

   

        return true;
    }







    //bool ParticleMethod::Generate2DBgGrid()
    //{
    //    cfloat box_x_max = m_box_model[1];
    //    cfloat box_y_max = m_box_model[3];
    //    unsigned grid_x_num = (unsigned)(box_x_max / m_bgrid_cell_size) + 3;
    //    unsigned grid_y_num = (unsigned)(box_y_max / m_bgrid_cell_size) + 3;
    //    m_bgrid_size = sk::cvector2ui(grid_x_num, grid_y_num);

    //    m_2d_background_grid = (BGrid2D*)malloc(sizeof(BGrid2D) * grid_x_num * grid_y_num);

    //    sk::MarchingSquares ms;
    //    ms.set_params(grid_x_num, grid_y_num, m_bgrid_cell_size, m_2d_geometry);
    //    ms.perform();
    //    ms.calc_sdf(m_2d_background_grid);
    //    m_bgrid_cell_flag = ms.get_cell_flag();

    //    // [新增] 后处理：修正孔洞区域的标记
    //// 遍历所有被标记为内部(1)的网格点，如果它其实在孔洞里，改成外部(-1)
    //    for (int y = 0; y < grid_y_num; ++y)
    //    {
    //        for (int x = 0; x < grid_x_num; ++x)
    //        {
    //            int idx = y * grid_x_num + x;
    //            if (m_bgrid_cell_flag[idx] == 1) // 认为是内部
    //            {
    //                // 计算该网格点的物理坐标 (你需要确认 grid 原点和步长)
    //                // 这里假设 grid 起点是 (0,0)，步长是 m_bgrid_cell_size
    //                // 如果 MarchingSquares 内部有偏移，需要对齐
    //                cvector2d grid_pos(x * m_bgrid_cell_size, y * m_bgrid_cell_size);

    //                // 使用我们的 IsInsideDomain 进行二次检查
    //                if (!IsInsideDomain(grid_pos))
    //                {
    //                    m_bgrid_cell_flag[idx] = -1; // 修正为外部
    //                    // 你可能还需要重置该点的 SDF 值，或者让它保持原样(负数距离通常也代表外部)
    //                }
    //            }
    //        }
    //    }

    //    // 注意：如果孔洞很大，还需要处理 SDF 数值，
    //    // 因为 MarchingSquares 计算的 SDF 是到外环的距离。
    //    // 对于孔洞内部，SDF 应该是“到最近孔洞边界的距离(负值)”。
    //    // 简单的修正方法是：只修正 flag，让粒子生成器跳过这些区域。
    //    // 如果 SPH 需要精确的 SDF 梯度来避开孔洞边界，你需要计算点到所有孔洞边界的最小距离。

    //    return true;
    //}


    


    bool ParticleMethod::Perform()
    {
        NormalizeDomain();

        //开始生成网格
        std::cout<<"Start Generate Grid..."<<std::endl;
        std::clock_t start_time = std::clock();
        //计算曲率
        CalculateCurveCurvature();

        //生成背景网格
        Generate2DBgGrid();

        CalculateDensity();

        EstimateBoundaryParticleNum_MeshSize();
        EstimateDomainParticleNum_Eular();

        //生成粒子
        if (true)
        {
            CalculateBoundaryPoints1();
            GenerateParticles1();
        }
        else
        {
            //直接读取粒子数据
            ReadParticlesData_Boundary("D:/data/particlemethod/debug_quad/particles_boundary.xyz");
            ReadParticlesData_Domain("D:/data/particlemethod/debug_quad/particles_indomain.xyz");
        }
        RemoveDuplicatePoints(m_2d_feature_points, m_2d_boundary_particles);
        m_boundary_particle_num = m_2d_boundary_particles.size() + m_2d_feature_points.size();
        m_particle_num = m_indomain_particle_num + m_boundary_particle_num;

       Relaxation();

    

        RemoveParticlesOutOfDomain();
       ReorderBoundaryPoints();

       
        //三角化
        Triangulation_Triangle();
        // 输出原始三角形网格 (作为对比)
        write_stl_2d(m_debug_path + "mesh_tri_original.stl", m_2d_triangle_vertices, m_2d_triangle_indices);
        // [新增步骤]
        // [修改] 2. 使用分层算法合并四边形
       // MergeTrianglesToQuads_Layered();

        // 2. 对合并后的网格进行光顺 (Laplacian Smoothing)
       // [修改] 3. 使用正交化光顺
        // 迭代次数可以稍微多一点，learn_rate 设为 0.1~0.2 比较稳定
       // SmoothQuadMesh_Orthogonal(5000, 0.15);

        std::clock_t end_time = std::clock();
        std::cout << "Total time: " << (end_time - start_time) / (cfloat)CLOCKS_PER_SEC << "s" << std::endl;

       

        // 输出优化后的四边形网格 以前合并的逻辑，测试无用
        //write_obj_quad(m_debug_path + "mesh_quad_smoothed.obj", m_2d_triangle_vertices, m_2d_quad_indices);
      
       // [新增] 导出为 QMorph 可读的 .inp 格式
    // 假设 m_debug_path 类似于 "D:/data/..."
        write_inp_for_qmorph(m_debug_path + "qmorph_input.inp");
        write_obj_for_debug(m_debug_path + "check_mesh.obj");
      
        return true;
    }

    //写出STL格式文件
    void ParticleMethod::write_stl_2d(const std::string& file_path, std::vector<cvector2d>& vertices,
        std::vector<cvector3i>& triangle_indices)
    {
        //写出stl文件
        std::ofstream ofs(file_path, std::ios::out | std::ios::binary);
        if (!ofs.is_open())
        {
            std::cout << "Error: file open failed" << std::endl;
            return;
        }

        // 1. 写入文件头
        ofs << "solid " << std::endl;

        // 2. 写入三角形
        for (int i = 0; i < triangle_indices.size(); ++i)
        {
            int v0 = triangle_indices[i][0];
            int v1 = triangle_indices[i][1];
            int v2 = triangle_indices[i][2];
            ofs << "facet normal 0 0 0" << std::endl;
            ofs << "outer loop" << std::endl;
            ofs << "vertex " << vertices[v0].x() << " " << vertices[v0].y() << " 0.0" << std::endl;
            ofs << "vertex " << vertices[v1].x() << " " << vertices[v1].y() << " 0.0" << std::endl;
            ofs << "vertex " << vertices[v2].x() << " " << vertices[v2].y() << " 0.0" << std::endl;
            ofs << "endloop" << std::endl;
            ofs << "endfacet" << std::endl;
        }

        // 3. 写入文件尾
        ofs << "endsolid " << std::endl;

        ofs.close();
    }

    void ParticleMethod::EstimateBoundaryParticleNum_MeshSize()
    {
        cfloat total_quality1 = 0.0;
        #pragma omp parallel for reduction(+:total_quality1) schedule(static)
        for (long long i = 0; i < static_cast<long long>(m_2d_geometry.size()); ++i)
        {
            cvector2d& p0 = m_2d_geometry[i];
            cvector2d& p1 = m_2d_geometry[(i + 1) % m_2d_geometry.size()];

            cfloat mesh_size_abg1 = m_max_size;

            cfloat edge_length = (p1 - p0).norm();
            cfloat quality1 = edge_length / mesh_size_abg1;

            total_quality1 += quality1;
        }
        m_boundary_particle_num = size_t(total_quality1 + 1);
        m_boundary_particle_num = total_quality1 * 1.06;
    }

    void ParticleMethod::ReadParticlesData_Boundary(const std::string& file_path)
    {
        std::ifstream fin(file_path);
        if (!fin)
        {
            std::cout << "Failed to open file: " << file_path << std::endl;
            return;
        }

        std::string line;
        while (std::getline(fin, line))
        {
            std::istringstream iss(line);
            cvector2d p;
            iss >> p.x() >> p.y();
            m_2d_boundary_particles.emplace_back(p);
        }
        fin.close();
        m_boundary_particle_num = (size_t)m_2d_boundary_particles.size();

    }

    void ParticleMethod::ReadParticlesData_Domain(const std::string& file_path)
    {
        std::ifstream fin(file_path);
        if (!fin)
        {
            std::cout << "Failed to open file: " << file_path << std::endl;
            return;
        }

        std::string line;
        while (std::getline(fin, line))
        {
            std::istringstream iss(line);
            cvector2d p;
            iss >> p.x() >> p.y();
            m_2d_indomain_particles.emplace_back(p);
        }
        fin.close();
        m_indomain_particle_num = (size_t)m_2d_indomain_particles.size();
        m_particle_num = m_indomain_particle_num + m_boundary_particle_num;
       
    }

    void ParticleMethod::GenerateParticles1()
    {
        // 清空现有的内部粒子
        m_2d_indomain_particles.clear();

        // 使用设定的最大网格尺寸作为步长
        cfloat step = m_max_size;

        // 获取背景网格的相关参数用于判断点是否在域内
        sk::cvector2ui bgrid_size(m_bgrid_size.x() - 1, m_bgrid_size.y() - 1);

        // 遍历包围盒，生成规则网格点
        // 建议从稍微偏移一点的位置开始，避免点刚好落在边界上导致判断误差
        cfloat start_x = m_box_model[0];
        cfloat start_y = m_box_model[2];
        cfloat end_x = m_box_model[1];
        cfloat end_y = m_box_model[3];

        for (cfloat x = start_x; x <= end_x; x += step)
        {
            for (cfloat y = start_y; y <= end_y; y += step)
            {
                cvector2d grid_pos(x, y);

                // 使用原有的哈希函数计算点所在的背景网格索引
                unsigned hash_value = calc_grid_hashvalue(grid_pos, m_bgrid_cell_size, bgrid_size);

                // 防止哈希值越界（虽然通常不会）
                // if (hash_value >= m_bgrid_cell_flag_size) continue; 

                int label = m_bgrid_cell_flag[hash_value];
                bool is_inside = false;

                // 根据仿真类型判断点是否在有效区域内
                if (m_simulation_type)
                {
                    if (label == 1) ///内流
                    {
                        is_inside = true;
                    }
                }
                else
                {
                    if (label == -1)//外流
                    {
                        is_inside = true;
                    }
                }

                if (is_inside)
                {
                    m_2d_indomain_particles.push_back(grid_pos);
                }
            }
        }

        // 更新粒子数量记录
        m_indomain_particle_num = m_2d_indomain_particles.size();
        // m_particle_num 会在 Perform 函数中后续更新
    }

    //void ParticleMethod::GenerateParticles1()
    //{
    //    m_2d_indomain_particles.resize(m_indomain_particle_num);
    //    cfloat outfield_box[4];
    //    if (m_simulation_type)
    //    {
    //        outfield_box[0] = m_box_model[0];
    //        outfield_box[1] = m_box_model[1];
    //        outfield_box[2] = m_box_model[2];
    //        outfield_box[3] = m_box_model[3];
    //    }
    //    // 创建随机数生成器
    //    std::random_device rd;  // 使用随机设备获取种子
    //    std::mt19937 gen(rd()); // 使用Mersenne Twister引擎
    //    std::uniform_real_distribution<> disx(outfield_box[0], outfield_box[1]); // 定义分布范围
    //    std::uniform_real_distribution<> disy(outfield_box[2], outfield_box[3]); // 定义分布范围
    //    {
    //        sk::cvector2ui bgrid_size(m_bgrid_size.x() - 1, m_bgrid_size.y() - 1);
    //        uint i = 0;
    //        while (i < m_indomain_particle_num)
    //        {
    //            cfloat x = disx(gen);
    //            cfloat y = disy(gen);
    //            cvector2d grid_pos(x, y);
    //            unsigned hash_value = calc_grid_hashvalue(grid_pos, m_bgrid_cell_size, bgrid_size);
    //            int& label = m_bgrid_cell_flag[hash_value];
    //            if (m_simulation_type)
    //            {
    //                if (label == 1) ///内流
    //                {
    //                    m_2d_indomain_particles[i] = cvector2d(x, y);
    //                    ++i;
    //                }
    //            }
    //            else
    //            {
    //                if (label == -1)//外流
    //                {
    //                    m_2d_indomain_particles[i] = cvector2d(x, y);
    //                    ++i;
    //                }
    //            }
    //        }
    //    }
    //  
    //}


    void ParticleMethod::EstimateDomainParticleNum_Eular()
    {
        m_domain_quality = 0.0;
        cfloat total_domain_triangle = 0.0;
        cfloat cell_area = m_bgrid_cell_size * m_bgrid_cell_size * 0.9;

        // 1. 将 unsigned 改为 int，或者提前计算好边界
        // OpenMP collapse 对循环变量类型和边界比较敏感，建议保持一致
        int grid_x_num = static_cast<int>(m_bgrid_size.x());
        int grid_y_num = static_cast<int>(m_bgrid_size.y());

        // 2. 提前计算循环终止条件，避免在 for 语句中做 static_cast
        int loop_limit_y = grid_y_num - 1;
        int loop_limit_x = grid_x_num - 1;

        // 注意：ps 数组必须在循环内部定义，或者是 private 的

#pragma omp parallel for collapse(2) reduction(+:total_domain_triangle) schedule(static)
        for (int j = 0; j < loop_limit_y; ++j)
        {
            for (int i = 0; i < loop_limit_x; ++i) // 此时这里是非常标准的 int 比较
            {
                // 3. ps 移到这里！每个线程必须有自己独立的 ps 数组
                unsigned ps[4];

                // 注意：这里访问 m_bgrid_cell_flag 时，索引计算要确保 grid_x_num 是原始宽度
                int& label = m_bgrid_cell_flag[i + j * (grid_x_num - 1)];

                if (label == -1 || label == 0)
                    continue;

                // 注意：这里计算 ps 索引时使用原始的 unsigned 类型或者转回去，确保逻辑没变
                ps[0] = j * grid_x_num + i;
                ps[1] = (j + 1) * grid_x_num + i;
                ps[2] = (j + 1) * grid_x_num + i + 1;
                ps[3] = j * grid_x_num + i + 1;

                cfloat area = CalculateTriangleArea(m_max_size);
                cfloat num = cell_area / area;

                if (label == 1)
                {
                    total_domain_triangle += num;
                }
            }
        }

        m_particle_num = (size_t)((total_domain_triangle + m_boundary_particle_num + 2) / 2);
        m_indomain_particle_num = m_particle_num - m_boundary_particle_num;
    }
  /*  void ParticleMethod::EstimateDomainParticleNum_Eular()
    {
        m_domain_quality = 0.0;
        cfloat total_domain_triangle = 0.0;
        cfloat cell_area = m_bgrid_cell_size * m_bgrid_cell_size * 0.9;
        unsigned ps[4];
        unsigned grid_x_num = m_bgrid_size.x();
        unsigned grid_y_num = m_bgrid_size.y();
        #pragma omp parallel for collapse(2) reduction(+:total_domain_triangle) schedule(static)
        for (int j = 0; j < static_cast<int>(grid_y_num - 1); ++j)
        {
            for (int i = 0; i < static_cast<int>(grid_x_num - 1); ++i)
            {
                int& label = m_bgrid_cell_flag[i + j * (grid_x_num - 1)];
                if (label == -1 || label == 0)
                    continue;

                ps[0] = j * grid_x_num + i;
                ps[1] = (j + 1) * grid_x_num + i;
                ps[2] = (j + 1) * grid_x_num + i + 1;
                ps[3] = j * grid_x_num + i + 1;

                cfloat area = CalculateTriangleArea(m_max_size);
                cfloat num = cell_area / area;
                if (label == 1)
                {
                    total_domain_triangle += num;
                }
            }
        }

        m_particle_num = (size_t)((total_domain_triangle + m_boundary_particle_num + 2) / 2);
        m_indomain_particle_num = m_particle_num - m_boundary_particle_num;
    }*/

    void ParticleMethod::RemoveParticlesOutOfDomain()
    {
        // 使用背景网格尺寸
        sk::cvector2ui bgrid_size(m_bgrid_size.x() - 1, m_bgrid_size.y() - 1);

        // 从后往前遍历
        for (int i = m_2d_particle_refined.size() - 1; i >= 0; --i)
        {
            // 【核心修正】绝对保护边界粒子！
            // 只要索引属于边界粒子范围，无论它在哪里，都不要删除。
            // 投影排序算法会将它们强制拉回到曲线上。
            if (i >= m_indomain_particle_num) continue;

            cvector2d& p = m_2d_particle_refined[i];

            // 计算网格哈希
            unsigned hash_value = calc_grid_hashvalue(p, m_bgrid_cell_size, bgrid_size);

            // 情况1：粒子跑出了背景网格的物理范围（飞了）
            if (hash_value == 0xffffffff || hash_value >= (m_bgrid_size.x() * m_bgrid_size.y()))
            {
                m_indomain_particle_num--;
                m_2d_particle_refined.erase(m_2d_particle_refined.begin() + i);
                continue;
            }

            // 情况2：粒子在几何体外部（背景网格标记为 -1）
            int label = m_bgrid_cell_flag[hash_value];
            if (label == -1)
            {
                // 只删除内部粒子
                m_indomain_particle_num--;
                m_2d_particle_refined.erase(m_2d_particle_refined.begin() + i);
            }
        }

        // 更新总数 (边界粒子数量应当保持不变，或者只在重排序阶段微调)
        m_particle_num = m_2d_particle_refined.size();

        // 重新校准边界粒子数量（以防万一）
        m_boundary_particle_num = m_particle_num - m_indomain_particle_num;

        std::cout << "Cleaned Particles. Remaining: " << m_particle_num
            << " (Boundary: " << m_boundary_particle_num << " kept safe)" << std::endl;
    }

    // 辅助函数：计算点到线段的最近点参数 t，以及距离平方
       // 返回值: pair<t, dist_sqr>。 t在 [0, 1] 之间
    std::pair<cfloat, cfloat> PointToSegmentDistance(const cvector2d& p, const cvector2d& a, const cvector2d& b)
    {
        cvector2d ab = b - a;
        cvector2d ap = p - a;
        cfloat len_sqr = ab.dot(ab);
        if (len_sqr < 1e-10) // 零长线段
            return { 0.0, ap.dot(ap) };

        cfloat t = ap.dot(ab) / len_sqr;
        t = std::max((cfloat)0.0, std::min((cfloat)1.0, t)); // 限制在线段内

        cvector2d closest = a + ab * t;
        cvector2d diff = p - closest;
        return { t, diff.dot(diff) };
    }

    void ParticleMethod::ReorderBoundaryPoints()
    {
        if (m_2d_geometry.empty() || m_boundary_particle_num == 0) return;

        // 1. 预计算原始几何每条边的长度和累积长度
        std::vector<cfloat> segment_lengths;
        std::vector<cfloat> accum_lengths;
        cfloat total_geom_length = 0.0;

        accum_lengths.push_back(0.0);
        // 注意：m_2d_geometry 应该是闭合的（首尾点相同），我们在 ReadModelData 里保证了
        for (size_t i = 0; i < m_2d_geometry.size() - 1; ++i)
        {
            cfloat len = (m_2d_geometry[i + 1] - m_2d_geometry[i]).norm();
            segment_lengths.push_back(len);
            total_geom_length += len;
            accum_lengths.push_back(total_geom_length);
        }

        // 2. 收集当前的边界粒子
        std::vector<cvector2d> current_boundary_points;
        current_boundary_points.reserve(m_boundary_particle_num);
        for (size_t i = 0; i < m_boundary_particle_num; ++i)
        {
            current_boundary_points.push_back(m_2d_particle_refined[m_indomain_particle_num + i]);
        }

        // 3. 将每个粒子投影到几何体上，计算其“全局位置参数” (Global Arc Length)
        // 结构: <全局参数, 原始索引>
        typedef std::pair<cfloat, int> ParamIndexPair;
        std::vector<ParamIndexPair> sorted_indices;
        sorted_indices.reserve(m_boundary_particle_num);

        for (int i = 0; i < current_boundary_points.size(); ++i)
        {
            const auto& p = current_boundary_points[i];

            // 寻找最近的几何边
            int best_segment_idx = 0;
            cfloat best_t = 0.0;
            cfloat min_dist_sqr = std::numeric_limits<cfloat>::max();

            for (size_t j = 0; j < m_2d_geometry.size() - 1; ++j)
            {
                auto res = PointToSegmentDistance(p, m_2d_geometry[j], m_2d_geometry[j + 1]);
                if (res.second < min_dist_sqr)
                {
                    min_dist_sqr = res.second;
                    best_segment_idx = j;
                    best_t = res.first;
                }
            }

            // 计算该粒子在整个曲线上的绝对位置 = 当前边之前的累积长度 + 当前边内的长度
            cfloat global_param = accum_lengths[best_segment_idx] + best_t * segment_lengths[best_segment_idx];
            sorted_indices.push_back({ global_param, i });
        }

        // 4. 根据全局参数进行排序
        // 这保证了粒子是严格按照几何体的走向排列的
        std::sort(sorted_indices.begin(), sorted_indices.end());

        // 5. 重建有序的边界列表并去重
        std::vector<cvector2d> boundary_points_ordered;
        boundary_points_ordered.reserve(m_boundary_particle_num);

        // 去重阈值：如果两个点在曲线上的参数位置极其接近，或者物理距离极近，则丢弃
        cfloat min_gap = m_min_size * 0.5;

        for (size_t i = 0; i < sorted_indices.size(); ++i)
        {
            int original_idx = sorted_indices[i].second;
            cvector2d p = current_boundary_points[original_idx];

            if (boundary_points_ordered.empty())
            {
                boundary_points_ordered.push_back(p);
            }
            else
            {
                cvector2d& last_p = boundary_points_ordered.back();
                // 检查物理距离
                if ((p - last_p).norm() > min_gap)
                {
                    boundary_points_ordered.push_back(p);
                }
            }
        }

        // 检查首尾是否过近（闭合处去重）
        if (boundary_points_ordered.size() > 2)
        {
            if ((boundary_points_ordered.front() - boundary_points_ordered.back()).norm() < min_gap)
            {
                boundary_points_ordered.pop_back();
            }
        }

        // 6. 最终更新粒子数据
        m_2d_particle_refined.erase(m_2d_particle_refined.begin() + m_indomain_particle_num, m_2d_particle_refined.end());
        m_2d_particle_refined.insert(m_2d_particle_refined.end(), boundary_points_ordered.begin(), boundary_points_ordered.end());

        m_boundary_particle_num = boundary_points_ordered.size();
        m_particle_num = m_2d_particle_refined.size();

        std::cout << "Projection Reordered Points: " << m_boundary_particle_num << std::endl;
    }

    void ParticleMethod::Triangulation_Triangle()
    {
        // 输入数据
        triangulateio in, out;

        // 初始化为零
        memset(&in, 0, sizeof(triangulateio));
        memset(&out, 0, sizeof(triangulateio));

        // 设定顶点个数
        in.numberofpoints = m_2d_particle_refined.size();
        in.pointlist = (double*)malloc(in.numberofpoints * 2 * sizeof(double));

        for (size_t i = 0; i < in.numberofpoints; ++i)
        {
            in.pointlist[i * 2 + 0] = m_2d_particle_refined[i].x();
            in.pointlist[i * 2 + 1] = m_2d_particle_refined[i].y();
        }
        
        int num_segments = m_2d_particle_refined.size() - m_indomain_particle_num;
        in.numberofsegments = num_segments;
        in.segmentlist = (int*)malloc(in.numberofsegments * 2 * sizeof(int));
        for (int i = 0; i < num_segments - 1; ++i)
        {
            in.segmentlist[i * 2 + 0] = m_indomain_particle_num + i;
            in.segmentlist[i * 2 + 1] = m_indomain_particle_num + i + 1;
        }
        in.segmentlist[num_segments * 2 - 2] = m_indomain_particle_num + num_segments - 1;
        in.segmentlist[num_segments * 2 - 1] = m_indomain_particle_num;
       
        triangulate(const_cast<char*>("pqzQ"), &in, &out, nullptr);
        // 1. 设定参数
        // "p": 处理多边形 (Respect segments)
        // "q": 质量控制 (Quality mesh, 消除小角度)
        // "z": 零基索引 (Zero-based numbering, 关键参数)
        // "Q": 静默模式 (Quiet)
        //triangulate(const_cast<char*>("pqzQ"), &in, &out, nullptr);

        for (int i = 0; i < out.numberofpoints; ++i)
        {
            m_2d_triangle_vertices.emplace_back(out.pointlist[i * 2 + 0], out.pointlist[i * 2 + 1]);
        }
        for (int i = 0; i < out.numberoftriangles; ++i)
        {
            // 【修正】因为使用了 'z' 参数，out.trianglelist 已经是 0 开始的了。
            // 绝对不要再减 1 了！
            int i0 = out.trianglelist[i * 3 + 0];
            int i1 = out.trianglelist[i * 3 + 1];
            int i2 = out.trianglelist[i * 3 + 2];

           
            cvector3i t(i0, i1, i2);
            m_2d_triangle_indices.emplace_back(t);
        }

        // 释放资源
        free(in.pointlist);
        free(in.segmentlist);
        free(out.pointlist);
        free(out.trianglelist);
    }


 



    // 辅助函数：计算四边形的质量 (0~1, 1为正方形)
    // 基于对角线长度比和内角
    cfloat CalculateQuadQuality(const cvector2d& p0, const cvector2d& p1, const cvector2d& p2, const cvector2d& p3) {
        // 简单度量：最小内角 / 90度 (近似) 或者 长宽比
        // 这里使用更简单的度量：检查凸性 + 角度偏差
        // 实际工程中通常使用形函数雅可比行列式

        // 1. 检查凸性 (利用叉乘方向一致性)
        cfloat c1 = (p1 - p0).x() * (p2 - p1).y() - (p1 - p0).y() * (p2 - p1).x();
        cfloat c2 = (p2 - p1).x() * (p3 - p2).y() - (p2 - p1).y() * (p3 - p2).x();
        cfloat c3 = (p3 - p2).x() * (p0 - p3).y() - (p3 - p2).y() * (p0 - p3).x();
        cfloat c4 = (p0 - p3).x() * (p1 - p0).y() - (p0 - p3).y() * (p1 - p0).x();

        if (!((c1 > 0 && c2 > 0 && c3 > 0 && c4 > 0) || (c1 < 0 && c2 < 0 && c3 < 0 && c4 < 0))) {
            return -1.0; // 凹四边形，不可接受
        }

        // 2. 计算对角线长度差 (正方形对角线相等)
        cfloat d1 = (p2 - p0).norm();
        cfloat d2 = (p3 - p1).norm();
        cfloat ratio = std::min(d1, d2) / std::max(d1, d2);

        return ratio;
    }

    // 在 ParticleMethod.cpp 中

     // =========================================================
     // 辅助结构与函数
     // =========================================================

    struct EdgeKey {
        int v0, v1;
        EdgeKey(int a, int b) {
            if (a < b) { v0 = a; v1 = b; }
            else { v0 = b; v1 = a; }
        }
        bool operator<(const EdgeKey& other) const {
            if (v0 != other.v0) return v0 < other.v0;
            return v1 < other.v1;
        }
        bool operator==(const EdgeKey& other) const {
            return v0 == other.v0 && v1 == other.v1;
        }
    };

    // =========================================================
    // 1. 分层合并算法 (Layered Merging)
    // =========================================================

    void ParticleMethod::MergeTrianglesToQuads_Layered()
    {
        std::cout << "Merging triangles to quads (Layered Approach)..." << std::endl;
        m_2d_quad_indices.clear();
        m_2d_leftover_triangles.clear();

        size_t num_tris = m_2d_triangle_indices.size();
        std::vector<bool> tri_processed(num_tris, false);
        size_t processed_count = 0;

        // 构建邻接信息：边 -> 三角形列表
        std::map<EdgeKey, std::vector<int>> edge_to_tris;
        for (int i = 0; i < num_tris; ++i) {
            cvector3i& t = m_2d_triangle_indices[i];
            for (int j = 0; j < 3; ++j) {
                edge_to_tris[EdgeKey(t[j], t[(j + 1) % 3])].push_back(i);
            }
        }

        int layer_idx = 0;
        while (processed_count < num_tris) {
            // 1. 识别当前层的“活动边界”
            // 定义：有一条边只属于一个“未处理”的三角形，或者属于一个已处理和一个未处理（即分界线）
            // 我们寻找的是：属于当前未处理区域的外轮廓边

            std::vector<int> current_layer_tris;
            std::set<int> layer_tri_set;

            // 扫描所有未处理三角形，找到暴露在边界上的那些
            // (优化：实际工程中应维护一个Front列表，这里简化为遍历)
            bool found_any = false;

            for (int i = 0; i < num_tris; ++i) {
                if (tri_processed[i]) continue;

                cvector3i& t = m_2d_triangle_indices[i];
                bool is_on_boundary = false;

                // 检查三条边
                for (int j = 0; j < 3; ++j) {
                    EdgeKey ek(t[j], t[(j + 1) % 3]);
                    const auto& adj_tris = edge_to_tris[ek];

                    // 边界条件：
                    // 1. 物理边界（邻居数 < 2）
                    // 2. 虚拟边界（邻居是已处理的三角形）
                    bool boundary_edge = false;
                    if (adj_tris.size() < 2) {
                        boundary_edge = true;
                    }
                    else {
                        for (int neighbor_idx : adj_tris) {
                            if (neighbor_idx != i && tri_processed[neighbor_idx]) {
                                boundary_edge = true;
                                break;
                            }
                        }
                    }

                    if (boundary_edge) {
                        is_on_boundary = true;
                        break;
                    }
                }

                if (is_on_boundary) {
                    if (layer_tri_set.find(i) == layer_tri_set.end()) {
                        current_layer_tris.push_back(i);
                        layer_tri_set.insert(i);
                    }
                    found_any = true;
                }
            }

            if (!found_any) {
                // 剩下的是孤岛，全部标记为剩余
                for (int i = 0; i < num_tris; ++i) {
                    if (!tri_processed[i]) {
                        m_2d_leftover_triangles.push_back(m_2d_triangle_indices[i]);
                        tri_processed[i] = true;
                        processed_count++;
                    }
                }
                break;
            }

            // 2. 在当前层内进行合并 (Chain Merging)
            // 简单策略：按照三角形在列表中的顺序（通常 Delaunay 生成的顺序有一定空间局部性，或者重新排序）
            // 这里我们尝试对 current_layer_tris 进行贪心配对

            std::vector<bool> local_processed(current_layer_tris.size(), false);

            for (int i = 0; i < current_layer_tris.size(); ++i) {
                if (local_processed[i]) continue;

                int t1_idx = current_layer_tris[i];
                if (tri_processed[t1_idx]) continue; // Double check

                // 寻找这一层中最好的邻居
                int best_neighbor = -1;
                cfloat best_quality = -1.0;
                int best_v0 = -1, best_v1 = -1, best_v2 = -1, best_v3 = -1;

                cvector3i& t1 = m_2d_triangle_indices[t1_idx];

                // 检查 t1 的三个邻居
                for (int j = 0; j < 3; ++j) {
                    int u = t1[j];
                    int v = t1[(j + 1) % 3];
                    int t1_op = t1[(j + 2) % 3];

                    const auto& adj = edge_to_tris[EdgeKey(u, v)];
                    for (int n_idx : adj) {
                        if (n_idx == t1_idx || tri_processed[n_idx]) continue;

                        // 关键约束：邻居必须也在当前层！
                        if (layer_tri_set.find(n_idx) == layer_tri_set.end()) continue;

                        // 找到 t2 的相对点
                        cvector3i& t2 = m_2d_triangle_indices[n_idx];
                        int t2_op = -1;
                        for (int k = 0; k < 3; ++k) if (t2[k] != u && t2[k] != v) t2_op = t2[k];

                        // 计算合并后的四边形质量 (u, t2_op, v, t1_op)
                        // 注意顶点顺序需要校验凸性
                        // 假设公共边是 u-v
                        // Quad: u -> t2_op -> v -> t1_op

                        // 简化的“垂直方向一个三角形”原则：
                        // 我们倾向于合并那些共享边是“径向”的，而不是“切向”的。
                        // 但在无结构网格中很难严格定义。
                        // 我们使用形状规则度作为导向。

                        // 检查对角线比率
                        cfloat d1 = (m_2d_triangle_vertices[u] - m_2d_triangle_vertices[v]).norm(); // 公共边
                        cfloat d2 = (m_2d_triangle_vertices[t1_op] - m_2d_triangle_vertices[t2_op]).norm(); // 新对角线
                        cfloat ratio = std::min(d1, d2) / std::max(d1, d2);

                        if (ratio > best_quality) {
                            best_quality = ratio;
                            best_neighbor = n_idx;
                            // 记录四边形索引 (逆时针)
                            // T1: u, v, t1_op (假设CCW) -> Edge u->v
                            // T2: v, u, t2_op 
                            // Quad: u, t2_op, v, t1_op
                            best_v0 = u;
                            best_v1 = t2_op;
                            best_v2 = v;
                            best_v3 = t1_op;
                        }
                    }
                }

                if (best_neighbor != -1) {
                    // 合并成功
                    m_2d_quad_indices.emplace_back(best_v0, best_v1, best_v2, best_v3);
                    tri_processed[t1_idx] = true;
                    tri_processed[best_neighbor] = true;
                    processed_count += 2;

                    // 标记局部已处理，避免同一层重复使用
                    // 找到 neighbor 在 local list 中的位置并标记（非必须，tri_processed已处理）
                }
                else {
                    // 这一层没找到配对，留到下一层或者作为剩余
                    // 暂时不标记为 processed，让它在下一层继续寻找，或者最后变成 leftover
                    // 但为了避免死循环，如果它在这一层完全孤立（没有同层邻居），则必须处理
                    // 这里的逻辑是：如果没配对，就不动，等下一圈它自然变成更外层
                }
            }

            // 检查：如果这一轮没有合并任何三角形，为了防止死循环，将当前层所有未处理的标记为 leftover
            bool any_merged_in_layer = false;
            for (int idx : current_layer_tris) {
                if (tri_processed[idx]) any_merged_in_layer = true;
            }

            if (!any_merged_in_layer) {
                for (int idx : current_layer_tris) {
                    if (!tri_processed[idx]) {
                        m_2d_leftover_triangles.push_back(m_2d_triangle_indices[idx]);
                        tri_processed[idx] = true;
                        processed_count++;
                    }
                }
            }

            layer_idx++;
            std::cout << "Layer " << layer_idx << " finished. Processed " << processed_count << "/" << num_tris << std::endl;
        }
    }

    // =========================================================
    // 2. 正交化光顺 (Orthogonal Smoothing)
    // =========================================================

    void ParticleMethod::SmoothQuadMesh_Orthogonal(int iterations, cfloat learn_rate)
    {
        std::cout << "Smoothing quads (Orthogonal Optimization)..." << std::endl;

        // 构建四边形邻接关系：节点 -> 所属四边形列表
        std::vector<std::vector<int>> node_to_quads(m_2d_triangle_vertices.size());
        for (int i = 0; i < m_2d_quad_indices.size(); ++i) {
            const auto& q = m_2d_quad_indices[i];
            for (int k = 0; k < 4; ++k) node_to_quads[q[k]].push_back(i);
        }

        std::vector<cvector2d> new_pos = m_2d_triangle_vertices;

        for (int iter = 0; iter < iterations; ++iter) {
            cfloat max_move = 0.0;

            // 仅移动内部节点
            for (int i = 0; i < m_indomain_particle_num; ++i) {
                if (node_to_quads[i].empty()) continue;

                cvector2d current_p = m_2d_triangle_vertices[i];
                cvector2d force(0.0, 0.0);
                int quad_count = 0;

                // 对每个连接的四边形，计算理想的直角位置
                for (int q_idx : node_to_quads[i]) {
                    const cvector4i& q = m_2d_quad_indices[q_idx];

                    // 找到 i 在 q 中的位置 (0,1,2,3)
                    int idx_in_q = -1;
                    for (int k = 0; k < 4; ++k) if (q[k] == i) idx_in_q = k;

                    // 获取左右邻居和对角节点
                    cvector2d p_left = m_2d_triangle_vertices[q[(idx_in_q + 3) % 4]]; // 前一个
                    cvector2d p_right = m_2d_triangle_vertices[q[(idx_in_q + 1) % 4]]; // 后一个
                    cvector2d p_diag = m_2d_triangle_vertices[q[(idx_in_q + 2) % 4]]; // 对角

                    // 目标 1: 拉普拉斯项 (位于邻居中心)
                    cvector2d target_lap = (p_left + p_right) * 0.5;

                    // 目标 2: 正交项 (菱形修正)
                    // 如果是正方形，current_p 应该使得 p_left -> current -> p_right 构成直角
                    // 且 current_p + p_diag = p_left + p_right (平行四边形法则)
                    cvector2d target_ortho = p_left + p_right - p_diag;

                    // 综合力：主要推向正交位置
                    force += (target_ortho - current_p);
                    quad_count++;
                }

                if (quad_count > 0) {
                    force = force / (cfloat)quad_count;

                    // 限制单步移动量，防止震荡
                    cfloat move_dist = force.norm() * learn_rate;
                    if (move_dist > m_max_size * 0.5) {
                        force = force * (m_max_size * 0.5 / force.norm());
                    }

                    new_pos[i] += force * learn_rate;
                    max_move = std::max(max_move, (new_pos[i] - current_p).norm());
                }
            }
            m_2d_triangle_vertices = new_pos;
            if (max_move < 1e-5) break; // 收敛
        }
    }

   

    // 简单的 OBJ 导出函数
    void ParticleMethod::write_obj_quad(const std::string& file_path,
        const std::vector<cvector2d>& vertices,
        const std::vector<cvector4i>& quad_indices)
    {
        std::ofstream ofs(file_path);
        if (!ofs) return;

        ofs << "# Quad Mesh" << std::endl;
        for (const auto& v : vertices) {
            ofs << "v " << v.x() << " " << v.y() << " 0.0" << std::endl;
        }

        for (const auto& q : quad_indices) {
            // OBJ 索引从 1 开始
            ofs << "f " << q[0] + 1 << " " << q[1] + 1 << " " << q[2] + 1 << " " << q[3] + 1 << std::endl;
        }

        // 如果有剩余三角形也输出
        for (const auto& t : m_2d_leftover_triangles) {
            ofs << "f " << t[0] + 1 << " " << t[1] + 1 << " " << t[2] + 1 << std::endl;
        }

        ofs.close();
    }

    namespace
    {
        cvector2d interpolate(cvector2d& aPoint, cvector2d& bPoint, cfloat aValue, cfloat bValue, cfloat iso) {

            if (iso == aValue)
                return aPoint;
            if (iso == bValue)
                return bPoint;
            cfloat mu;
            cvector2d newPoint;
            mu = (iso - aValue) / (bValue - aValue);
            newPoint = aPoint + mu * (bPoint - aPoint);
            return newPoint;
        }
    }
    void ParticleMethod::CalculateBoundaryPoints1()
    {
        m_2d_boundary_particles.clear();
        //这里实现BertianCurve算法

        std::vector<cfloat> param;
        param.push_back(0);
        int ncurve = m_2d_geometry.size();
        for (int i = 1; i < ncurve; ++i) {
            param.push_back(param.back() + (m_2d_geometry[i - 1] - m_2d_geometry[i]).norm());
        }

        auto find_span = [&param](cfloat u) {
            int low = 0;
            int high = param.size() - 1;
            if (u <= param[low])
                return 0;
            else if (u >= param[high]) {
                return high;
            }
            int mid = (int)std::floor((low + high) / 2.0);
            while (u < param[mid] || u >= param[mid + 1])
            {
                if (u < param[mid])
                {
                    high = mid;
                }
                else
                {
                    low = mid;
                }
                mid = (int)std::floor((low + high) / 2.0);
            }
            return mid;
            };
        m_2d_boundary_particles.push_back(m_2d_geometry[0]);
        cfloat total_len = param.back();
        double mesh_size = (total_len / cfloat(m_boundary_particle_num));
        cfloat curlen = mesh_size;
        for (int i = 1; i < m_boundary_particle_num; ++i) {
            if (curlen > total_len) {
                curlen = curlen - total_len;
            }
            int id = find_span(curlen);
            if (id < param.size() - 1)
            {
                m_2d_boundary_particles.push_back(interpolate(m_2d_geometry[id], m_2d_geometry[id + 1], param[id], param[id + 1], curlen));
            }
            else
            {
                m_2d_boundary_particles.push_back(m_2d_geometry.back());
            }
            curlen += mesh_size;
        }

      
   
        
        //去除重复特征点
        RemoveDuplicatePoints(m_2d_feature_points, m_2d_boundary_particles);
        m_boundary_particle_num = m_2d_boundary_particles.size() + m_2d_feature_points.size();
       
    }










    // 在 ParticleMethod.cpp 中添加以下实现

    void ParticleMethod::write_inp_for_qmorph(const std::string& file_path)
    {
        std::ofstream ofs(file_path);
        if (!ofs.is_open())
        {
            std::cout << "Error: Could not open file " << file_path << " for writing .inp" << std::endl;
            return;
        }

        std::cout << "Exporting QMorph INP file: " << file_path << std::endl;

        // 1. 写入 Header (模拟 Abaqus 格式)
        ofs << "*Heading" << std::endl;
        ofs << " SPH Generated Mesh for QMorph" << std::endl;

        // 2. 写入节点 (*Node)
        // 格式: ID, x, y, z
        ofs << "*Node" << std::endl;
        for (size_t i = 0; i < m_2d_triangle_vertices.size(); ++i)
        {
            // 索引从 1 开始
            ofs << (i + 1) << ", "
                << m_2d_triangle_vertices[i].x()*1000 << ", "
                << m_2d_triangle_vertices[i].y()*1000 << ", "
                << "0.0" << std::endl;
        }

        // 3. 写入边界边 (*Element, type=B21)
        // QMorph 的 doMeshInp 依靠这些边来定义网格边界
        ofs << "*Element, type=B21" << std::endl;

        // 边界点在 m_2d_particle_refined 中的起始位置
        // 注意：Triangulation_Triangle 生成的 vertices 顺序通常与 input 一致（除非加了点）
        // 我们假设 triangulation 没有打乱前 N 个点的顺序
        int start_idx = m_indomain_particle_num;
        int end_idx = m_2d_particle_refined.size() - 1;
        int num_boundary_points = end_idx - start_idx + 1;

        int elem_id = 1;

        // 写入外环边界 (B21)
        // 逻辑与 Triangulation_Triangle 中的 segmentlist 一致
        for (int i = 0; i < num_boundary_points; ++i)
        {
            int p1 = start_idx + i;
            int p2 = start_idx + (i + 1) % num_boundary_points; // 闭合回路

            // 输出格式: ElementID, Node1, Node2
            // 注意节点索引要 +1
            ofs << elem_id++ << ", " << (p1 + 1) << ", " << (p2 + 1) << std::endl;
        }

        // 4. (可选) 写入三角形单元 (*Element, type=CTRIA3)
        // 虽然 QMorph 的当前加载器可能只读 B21，但保留这些数据是个好习惯，
        // 万一你想修改 QMorph 直接读三角形，数据就在这里。
        ofs << "*Element, type=CTRIA3" << std::endl;
        for (size_t i = 0; i < m_2d_triangle_indices.size(); ++i)
        {
            // 格式: ElementID, Node1, Node2, Node3
            ofs << elem_id++ << ", "
                << (m_2d_triangle_indices[i][0] + 1) << ", "
                << (m_2d_triangle_indices[i][1] + 1) << ", "
                << (m_2d_triangle_indices[i][2] + 1) << std::endl;
        }

        ofs << "*End Part" << std::endl;
        ofs.close();
    }
    // 导出 OBJ 格式以便快速查看网格质量
    void ParticleMethod::write_obj_for_debug(const std::string& file_path)
    {
        std::ofstream ofs(file_path);
        if (!ofs.is_open())
        {
            std::cout << "Error: Could not open file " << file_path << " for writing .obj" << std::endl;
            return;
        }

        std::cout << "Exporting Debug OBJ file: " << file_path << std::endl;

        ofs << "# SPH Mesh Debug Output" << std::endl;

        // 1. 写入顶点 (v x y z)
        // 我们的网格是 2D 的，所以 z = 0.0
        for (const auto& v : m_2d_triangle_vertices)
        {
            ofs << "v " << v.x() << " " << v.y() << " 0.0" << std::endl;
        }

        // 2. 写入面 (f v1 v2 v3)
        // 注意：OBJ 文件的索引是从 1 开始的，而 C++ vector 是从 0 开始的，所以需要 +1
        for (const auto& t : m_2d_triangle_indices)
        {
            ofs << "f "
                << (t[0] + 1) << " "
                << (t[1] + 1) << " "
                << (t[2] + 1) << std::endl;
        }

        ofs.close();
    }
    // ParticleMethod.cpp







}

import numpy as np
from Bio.PDB import PDBParser
import math
import os

def calculate_geometric_center(coords):
    return np.mean(coords, axis=0)

def fit_plane_to_points(points):
    centroid = np.mean(points, axis=0)
    centered_points = points - centroid
    _, _, vh = np.linalg.svd(centered_points)
    normal = vh[2, :]
    magnitude = np.linalg.norm(normal)
    normal_unit = normal / magnitude
    return normal_unit

def get_residue_identifier(res):
    """获取残基的唯一标识符"""
    chain_id = res.get_parent().id
    res_num = res.id[1]
    return f"{chain_id}:{res_num}"

def calculate_projected_angle(normal1, normal2, drop_axis='z'):
    """
    计算两个法向量在排除指定维度后的二维投影之间的夹角（角度制）
    """
    if drop_axis == 'x':
        proj1 = np.array([0, normal1[1], normal1[2]])
        proj2 = np.array([0, normal2[1], normal2[2]])
    elif drop_axis == 'y':
        proj1 = np.array([normal1[0], 0, normal1[2]])
        proj2 = np.array([normal2[0], 0, normal2[2]])
    else:  # 'z'
        proj1 = np.array([normal1[0], normal1[1], 0])
        proj2 = np.array([normal2[0], normal2[1], 0])
    
    norm1, norm2 = np.linalg.norm(proj1), np.linalg.norm(proj2)
    if norm1 > 1e-10 and norm2 > 1e-10:
        cos_angle = np.dot(proj1, proj2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_deg = np.degrees(np.arccos(cos_angle))
        return angle_deg
    return None

def calculate_dihedral_angle(normal1, normal2):
    """
    计算两个平面之间的二面角（角度制）
    二面角等于两个法向量之间的夹角（取锐角）
    """
    dot_product = np.dot(normal1, normal2)
    dot_product = np.clip(dot_product, -1.0, 1.0)
    angle_rad = np.arccos(dot_product)
    angle_deg = np.degrees(angle_rad)
    
    # 二面角取锐角（0-90度）
    if angle_deg > 90:
        angle_deg = 180 - angle_deg
    
    return angle_deg

def analyze_g_quadruplex_manual(pdb_file, expected_tetrads, c_residues_to_analyze, drop_axis='z'):
    """
    手动指定G-四分体的分析函数
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('G4', pdb_file)
    
    # 存储找到的G-四分体
    tetrad_residues = []
    
    print("使用手动指定的G-四分体")
    
    for i, tetrad_spec in enumerate(expected_tetrads):
        tetrad = []
        for res_spec in tetrad_spec:
            # res_spec 格式: "A:1"
            chain_id, res_num = res_spec.split(':')
            res_num = int(res_num)
            
            # 在结构中查找残基
            found = False
            for model in structure:
                for chain in model:
                    if chain.id == chain_id:
                        for residue in chain:
                            if residue.id[1] == res_num and residue.resname in ['DG', 'G']:
                                tetrad.append(residue)
                                found = True
                                break
                    if found:
                        break
                if found:
                    break
            
            if not found:
                print(f"警告: 未找到残基 {res_spec}")
        
        if len(tetrad) == 4:
            tetrad_residues.append(tetrad)
            res_ids = [get_residue_identifier(res) for res in tetrad]
            print(f"手动指定的G-四分体 {i+1}: {res_ids}")
        else:
            print(f"警告: 四分体 {i+1} 残基数不足4个，跳过")
    
    if len(tetrad_residues) == 0:
        print("未找到有效的G-四分体")
        return None, None, None, None, None, None
    
    # 为每个G-四分体拟合平面
    all_tetrad_normals = []
    tetrad_descriptions = []
    plane_atom_names = ['C6', 'O6', 'N1', 'C2', 'N3', 'C4', 'C5', 'N7']
    
    for i, tetrad in enumerate(tetrad_residues):
        all_points = []
        res_id_list = []
        
        for res in tetrad:
            res_id = get_residue_identifier(res)
            res_id_list.append(res_id)
            
            for atom in res:
                if atom.name in plane_atom_names:
                    all_points.append(atom.get_coord())
        
        if len(all_points) < 3:
            print(f"警告: 四分体 {i+1} 可用于拟合平面的点不足")
            continue
        
        points_array = np.array(all_points)
        normal = fit_plane_to_points(points_array)
        all_tetrad_normals.append(normal)
        tetrad_name = f"Tetrad_{i+1}({'_'.join(res_id_list)})"
        tetrad_descriptions.append(tetrad_name)
        print(f"{tetrad_name} 法向量: [{normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f}]")
    
    if len(all_tetrad_normals) < 2:
        print("至少需要2个G-四分体进行角度分析")
        return structure, tetrad_residues, all_tetrad_normals, None, None, None
    
    # 统一法向量方向
    unified_normals = [all_tetrad_normals[0]]
    for i in range(1, len(all_tetrad_normals)):
        if np.dot(all_tetrad_normals[i], unified_normals[0]) < 0:
            unified_normals.append(-all_tetrad_normals[i])
        else:
            unified_normals.append(all_tetrad_normals[i])
    
    unified_normals = np.array(unified_normals)
    average_normal = np.mean(unified_normals, axis=0)
    average_normal = average_normal / np.linalg.norm(average_normal)
    
    print(f"\n平均G平面法向量: [{average_normal[0]:.3f}, {average_normal[1]:.3f}, {average_normal[2]:.3f}]")
    
    # 计算G-四分体平面的角度偏差
    print(f"\n排除 {drop_axis.upper()} 维度后的G-四分体角度偏差:")
    tetrad_results = {}
    
    for i, (name, normal) in enumerate(zip(tetrad_descriptions, unified_normals)):
        angle_deg = calculate_projected_angle(normal, average_normal, drop_axis=drop_axis)
        if angle_deg is not None:
            tetrad_results[name] = angle_deg
            print(f"{name}: {angle_deg:.2f}°")
    
    # 分析单个G碱基环平面
    print("\n分析单个G碱基环平面与平均G平面的角度差:")
    g_base_plane_atoms = ['N1', 'C2', 'N3', 'C4', 'C5', 'C6']  # G碱基环原子
    g_base_results = {}
    
    for tetrad_idx, tetrad in enumerate(tetrad_residues):
        for res in tetrad:
            res_id = get_residue_identifier(res)
            points = []
            
            for atom_name in g_base_plane_atoms:
                try:
                    atom = res[atom_name]
                    points.append(atom.get_coord())
                except KeyError:
                    continue
            
            if len(points) < 3:
                print(f"警告: 残基 {res_id} 可用于拟合平面的点不足")
                continue
            
            points_array = np.array(points)
            base_normal = fit_plane_to_points(points_array)
            
            # 计算与平均G平面的角度差（使用投影角度）
            angle_deg = calculate_projected_angle(base_normal, average_normal, drop_axis=drop_axis)
            if angle_deg is not None:
                g_base_results[res_id] = {
                    'normal': base_normal,
                    'angle': angle_deg,
                    'tetrad': tetrad_idx + 1
                }
                print(f"残基 {res_id} (四分体 {tetrad_idx+1}) 环平面法向量: [{base_normal[0]:.3f}, {base_normal[1]:.3f}, {base_normal[2]:.3f}]")
                print(f"  与平均G平面的角度差: {angle_deg:.2f}°")
    
    # 分析指定的C碱基环平面（使用二面角）
    print("\n分析指定C碱基环平面与平均G平面的二面角:")
    c_base_plane_atoms = ['N1', 'C2', 'N3', 'C4', 'C5', 'C6']  # C碱基环原子
    c_base_results = {}
    
    for c_res_spec in c_residues_to_analyze:
        # res_spec 格式: "A:1"
        chain_id, res_num = c_res_spec.split(':')
        res_num = int(res_num)
        
        # 在结构中查找残基
        found = False
        for model in structure:
            for chain in model:
                if chain.id == chain_id:
                    for residue in chain:
                        if residue.id[1] == res_num and residue.resname in ['DC', 'C']:
                            points = []
                            
                            for atom_name in c_base_plane_atoms:
                                try:
                                    atom = residue[atom_name]
                                    points.append(atom.get_coord())
                                except KeyError:
                                    continue
                            
                            if len(points) < 3:
                                print(f"警告: 残基 {c_res_spec} 可用于拟合平面的点不足")
                                continue
                            
                            points_array = np.array(points)
                            base_normal = fit_plane_to_points(points_array)
                            
                            # 计算与平均G平面的二面角
                            dihedral_angle = calculate_dihedral_angle(base_normal, average_normal)
                            if dihedral_angle is not None:
                                c_base_results[c_res_spec] = {
                                    'normal': base_normal,
                                    'angle': dihedral_angle
                                }
                                print(f"残基 {c_res_spec} 环平面法向量: [{base_normal[0]:.3f}, {base_normal[1]:.3f}, {base_normal[2]:.3f}]")
                                print(f"  与平均G平面的二面角: {dihedral_angle:.2f}°")
                            
                            found = True
                            break
                if found:
                    break
            if found:
                break
        
        if not found:
            print(f"警告: 未找到C碱基残基 {c_res_spec}")
    
    return structure, tetrad_residues, unified_normals, tetrad_results, g_base_results, c_base_results

def generate_pymol_script(structure, tetrad_residues, g_base_results, c_base_results, output_path, pdb_file_path):
    """
    生成PyMOL可视化脚本
    """
    colors = ["red", "blue", "green", "yellow", "magenta", "cyan", "orange", "purple"]
    
    script = "# PyMOL脚本 - G-四链体可视化\n"
    script += "cmd.delete('all')\n"
    script += f"cmd.load('{os.path.abspath(pdb_file_path)}')\n"
    
    # 可视化G-四分体
    for i, tetrad in enumerate(tetrad_residues):
        color = colors[i % len(colors)]
        selection_parts = []
        
        for res in tetrad:
            chain_id = res.get_parent().id
            res_num = res.id[1]
            selection_parts.append(f"(chain {chain_id} and resi {res_num})")
        
        selection = " or ".join(selection_parts)
        tetrad_name = f"tetrad_{i+1}"
        
        script += f"cmd.select('{tetrad_name}', '{selection}')\n"
        script += f"cmd.color('{color}', '{tetrad_name}')\n"
        script += f"cmd.show('sticks', '{tetrad_name}')\n"
    
    # 可视化G碱基环平面法向量
    script += "\n# G碱基环平面法向量可视化\n"
    for res_id, data in g_base_results.items():
        chain_id, res_num = res_id.split(':')
        res_num = int(res_num)
        normal = data['normal']
        
        # 获取残基中心点
        res_center = None
        for model in structure:
            for chain in model:
                if chain.id == chain_id:
                    for residue in chain:
                        if residue.id[1] == res_num:
                            atoms = [atom for atom in residue]
                            if atoms:
                                coords = np.array([atom.get_coord() for atom in atoms])
                                res_center = calculate_geometric_center(coords)
                                break
                    if res_center is not None:
                        break
            if res_center is not None:
                break
        
        if res_center is not None:
            # 创建法向量可视化对象
            vec_name = f"g_normal_{chain_id}_{res_num}"
            end_point = res_center + normal * 5  # 法向量长度5Å
            
            script += f"cmd.pseudoatom('{vec_name}_start', pos=[{res_center[0]}, {res_center[1]}, {res_center[2]}])\n"
            script += f"cmd.pseudoatom('{vec_name}_end', pos=[{end_point[0]}, {end_point[1]}, {end_point[2]}])\n"
            script += f"cmd.distance('{vec_name}', '{vec_name}_start', '{vec_name}_end')\n"
            script += f"cmd.hide('labels', '{vec_name}')\n"
            script += f"cmd.set('dash_radius', 0.1, '{vec_name}')\n"
            script += f"cmd.set('dash_color', 'purple', '{vec_name}')\n"
    
    # 可视化C碱基环平面法向量
    script += "\n# C碱基环平面法向量可视化\n"
    for res_spec, data in c_base_results.items():
        chain_id, res_num = res_spec.split(':')
        res_num = int(res_num)
        normal = data['normal']
        
        # 获取残基中心点
        res_center = None
        for model in structure:
            for chain in model:
                if chain.id == chain_id:
                    for residue in chain:
                        if residue.id[1] == res_num:
                            atoms = [atom for atom in residue]
                            if atoms:
                                coords = np.array([atom.get_coord() for atom in atoms])
                                res_center = calculate_geometric_center(coords)
                                break
                    if res_center is not None:
                        break
            if res_center is not None:
                break
        
        if res_center is not None:
            # 创建法向量可视化对象
            vec_name = f"c_normal_{chain_id}_{res_num}"
            end_point = res_center + normal * 5  # 法向量长度5Å
            
            script += f"cmd.pseudoatom('{vec_name}_start', pos=[{res_center[0]}, {res_center[1]}, {res_center[2]}])\n"
            script += f"cmd.pseudoatom('{vec_name}_end', pos=[{end_point[0]}, {end_point[1]}, {end_point[2]}])\n"
            script += f"cmd.distance('{vec_name}', '{vec_name}_start', '{vec_name}_end')\n"
            script += f"cmd.hide('labels', '{vec_name}')\n"
            script += f"cmd.set('dash_radius', 0.1, '{vec_name}')\n"
            script += f"cmd.set('dash_color', 'cyan', '{vec_name}')\n"
    
    script += "cmd.zoom('all')\n"
    
    with open(output_path, 'w') as f:
        f.write(script)
    
    print(f"\nPyMOL可视化脚本已保存至: {os.path.abspath(output_path)}")
    print(f"在PyMOL中运行: run {output_path} 来可视化结果")

# 主程序
if __name__ == "__main__":
    # 设置PDB文件路径
    pdb_file_path = "/Users/yi/desktop/yii/hn/实验记录/g4_dihe/2N2D/2N2D.pdb"
    
    # 手动指定G-四分体（根据实际结构调整）
    # 两层G-四链体示例：
    #expected_tetrads = [
    #    ["A:5", "A:9", "A:13", "A:16"],   # 第一个G平面
    #    ["A:6", "A:10", "A:14", "A:17"]    # 第二个G平面
    #]
    
    # 四层G-四链体示例：
    expected_tetrads = [
        ["A:1", "A:10", "A:13", "A:22"],   # 第一个G平面
        ["A:2", "A:9", "A:14", "A:21"],   # 第二个G平面
        ["A:3", "A:8", "A:15", "A:20"],   # 第三个G平面
        ["A:4", "A:7", "A:16", "A:19"]    # 第四个G平面
    ]
    
    # 当前结构（三层）
    #expected_tetrads = [
    #    ["A:2", "A:6", "A:14", "A:18"],
    #    ["A:3", "A:7", "A:15", "A:19"],
    #    ["A:4", "A:8", "A:16", "A:20"]
    #]
    
    # 指定要分析的C碱基残基
    c_residues_to_analyze = [
        "A:3", "A:4", "A:5", "A:6", "A:7", "A:8", "A:9", "A:10", "A:11", "A:12", "A:13", 
        "A:14","A:15", "A:16", "A:17", "A:18","A:19", "A:20", "A:21", "A:22", "A:23"
    ]
    
    # 设置要排除的维度 ('x', 'y', 或 'z')
    dimension_to_drop = 'z'  # 通常排除Z轴来研究平面内的扭转
    
    try:
        print("开始G-四链体分析...")
        structure, tetrads, normals, tetrad_results, g_base_results, c_base_results = analyze_g_quadruplex_manual(
            pdb_file_path, 
            expected_tetrads,
            c_residues_to_analyze,
            drop_axis=dimension_to_drop
        )
        
        if tetrad_results and g_base_results and c_base_results:
            print("\n===== 分析结果总结 =====")
            print(f"共分析 {len(tetrads)} 个G-四分体")
            
            print("\nG-四分体角度偏差:")
            for name, angle in tetrad_results.items():
                print(f"  {name}: {angle:.2f}°")
            
            print("\nG碱基环平面角度偏差:")
            for res_id, data in g_base_results.items():
                print(f"  残基 {res_id} (四分体 {data['tetrad']}): {data['angle']:.2f}°")
            
            print("\nC碱基环平面二面角:")
            for res_spec, data in c_base_results.items():
                print(f"  残基 {res_spec}: {data['angle']:.2f}°")
            
            # 生成PyMOL可视化脚本
            generate_pymol_script(structure, tetrads, g_base_results, c_base_results, "g4_visualization.py", pdb_file_path)
                
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
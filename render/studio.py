"""陶艺工作室的静态几何。所有尺寸沿用场景米制坐标。"""
from pathlib import Path

import numpy as np
import open3d as o3d

TURNTABLE_HEIGHT = .028
STUDIO_TABLE_SIZE = (.84, .64)
STUDIO_TABLE_BACK_OFFSET = .09
STUDIO_TABLE_THICKNESS = .05
STUDIO_BACKGROUND = np.array([218, 221, 220]) / 255.0  # #DADDDC 中性浅灰色


def clay_studio_pose(clay, table_top=.18, distance=.5):
    pose = np.eye(4)
    pose[:3, 3] = [0, -table_top + TURNTABLE_HEIGHT + clay.height / 2, -distance]
    return pose


def configure_studio_lighting(option):
    # legacy Visualizer 的光源参数通过其原生 RenderOption JSON 设置。
    option.load_from_json(str(Path(__file__).with_name("studio_render.json")))


def cylinder_y(radius, height, center, color):
    mesh = o3d.geometry.TriangleMesh.create_cylinder(radius, height, resolution=128, split=1)
    mesh.rotate(o3d.geometry.get_rotation_matrix_from_xyz((np.pi / 2, 0, 0)), center=(0, 0, 0))
    mesh.translate(center)
    mesh.paint_uniform_color(color)
    mesh.compute_vertex_normals()
    return mesh


def gingham_cloth(center, table_y, table_center, table_size):
    """斜铺格纹布，留出木面，四个角在桌沿外柔和地短垂。"""
    width, depth, cell = .79, .54, .022
    angle = np.radians(23)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    vertices, faces, colors = [], [], []
    us = np.linspace(-width/2, width/2, round(width/cell)+1)
    vs = np.linspace(-depth/2, depth/2, round(depth/cell)+1)
    palette = np.array([[.91, .85, .74], [.72, .43, .37], [.51, .19, .16]])
    half = np.asarray(table_size)/2
    subdivisions = 4
    for row in range(len(vs)-1):
        for col in range(len(us)-1):
            uu, vv = np.meshgrid(np.linspace(us[col], us[col+1], subdivisions+1),
                                 np.linspace(vs[row], vs[row+1], subdivisions+1))
            uv = np.column_stack((uu.ravel(), vv.ravel()))
            xz = uv @ rotation.T + center
            start = len(vertices)
            relative = xz - table_center
            excess = np.maximum(np.abs(relative)-half, 0)
            distance = np.linalg.norm(excess, axis=1)
            bend = .012
            angle_at_edge = np.minimum(distance/bend, np.pi/2)
            direction = np.sign(relative)*excess / np.maximum(distance[:, None], 1e-12)
            # 弧长先绕过桌沿，再竖直落下，避免把桌布做成向外延伸的硬板。
            hang = bend*(1-np.cos(angle_at_edge)) + np.maximum(distance-bend*np.pi/2, 0)
            folds = .0006*(1-np.exp(-distance/.025))*np.sin((uv[:, 0]+uv[:, 1])*35)
            xz = (np.clip(relative, -half, half) + table_center
                  + direction*(bend*np.sin(angle_at_edge)+folds)[:, None])
            yy = table_y + .0011 - hang + .00015*np.sin(uv[:, 0]*45)*np.sin(uv[:, 1]*39)
            vertices.extend(np.column_stack((xz[:, 0], yy, xz[:, 1])))
            for v in range(subdivisions):
                for u in range(subdivisions):
                    a = start+v*(subdivisions+1)+u
                    b = a+subdivisions+1
                    faces.extend(((a, b, a+1), (a+1, b, b+1)))
            color = palette[(row % 2) + (col % 2)]
            colors.extend(np.tile(color, (len(uv), 1)))
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                     o3d.utility.Vector3iVector(faces))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()
    return mesh


def decorative_tray(center, table_y):
    """带圆角矮边的空长方盘，四角用砖红小花和灰绿叶片点缀。"""
    width, depth, radius = .105, .255, .014

    def outline(w, d, r):
        result = []
        for cx, cz, angle in ((w/2-r, d/2-r, 0), (-w/2+r, d/2-r, 90),
                              (-w/2+r, -d/2+r, 180), (w/2-r, -d/2+r, 270)):
            for a in np.radians(np.linspace(angle, angle+90, 9)):
                result.append([cx+r*np.cos(a), cz+r*np.sin(a)])
        return np.asarray(result)

    # 沿截面逐环连接：底脚、外壁、圆润盘沿、弧形内壁、平盘底。
    # 灰白变化烘焙内壁根部的柔和暗部，避免整盘同亮度。
    profile = ((.003, .002, .79), (.001, .0028, .82),
               (0, .0045, .87), (0, .0115, .91),
               (.0003, .0138, .94), (.0012, .0154, .96),
               (.0025, .016, .965), (.004, .016, .965),
               (.0054, .0154, .95), (.0063, .014, .93),
               (.0068, .012, .90), (.0076, .0095, .875),
               (.009, .0075, .85), (.0108, .006, .84),
               (.013, .0052, .86), (.015, .005, .89),
               (.019, .005, .92), (.023, .005, .935))
    count = len(outline(width, depth, radius))
    vertices, faces, colors = [], [], []
    for inset, height, brightness in profile:
        ring = outline(width-2*inset, depth-2*inset, max(.004, radius-inset))
        vertices.extend([[x+center[0], table_y+height, z+center[1]] for x, z in ring])
        colors.extend([[brightness, brightness-.005, brightness-.025]]*count)
    # 内底用同心环承载浅凹面与对角压纹，避免靠异常法线制造三角断层。
    base_ring = outline(width-.046, depth-.046, .004)
    floor_half = np.array([width/2-.023, depth/2-.023])

    def relief(local):
        normalized = np.abs(local)/floor_half
        r = np.clip(np.max(normalized, axis=1), 0, 1)
        basin = (1-r*r)**2
        diagonal = np.exp(-((normalized[:, 0]-normalized[:, 1])/.075)**2)*4*r*(1-r)
        return .0007*basin+.00012*diagonal, .012*basin+.018*diagonal

    floor_levels = (.85, .70, .55, .40, .25, .10)
    for scale in floor_levels:
        ring = base_ring*scale
        drop, shade = relief(ring)
        vertices.extend([[x+center[0], table_y+.005-d, z+center[1]]
                         for (x, z), d in zip(ring, drop)])
        colors.extend(np.array([.935, .93, .91])[None, :]-shade[:, None])
    ring_count = len(profile)+len(floor_levels)
    for level in range(ring_count-1):
        for i in range(count):
            j = (i+1) % count
            a, b, c, d = level*count+i, level*count+j, (level+1)*count+i, (level+1)*count+j
            # outline 在 XZ 平面逆时针；外壁、盘沿、内壁均朝实体外侧。
            faces.extend(((a, c, b), (b, c, d)))
    underside = len(vertices)
    vertices.append([center[0], table_y+.002, center[1]])
    colors.append([.79, .785, .765])
    for i in range(count):
        faces.append((underside, i, (i+1)%count))
    floor = len(vertices)
    vertices.append([center[0], table_y+.0043, center[1]])
    colors.append([.923, .918, .898])
    inner_start = (ring_count-1)*count
    for i in range(count):
        faces.append((floor, inner_start+(i+1)%count, inner_start+i))
    # 花纹直接位于盘底四角，中央完整留空。
    def petal(cx, cz, rx, rz, color):
        start = len(vertices)
        outline_points = [[cx, cz]]
        for a in np.linspace(0, 2*np.pi, 12, endpoint=False):
            outline_points.append([cx+rx*np.cos(a), cz+rz*np.sin(a)])
        drop, _ = relief(np.asarray(outline_points)-center)
        vertices.extend([[x, table_y+.0052-d, z] for (x, z), d in zip(outline_points, drop)])
        colors.extend([color]*13)
        for i in range(12):
            faces.append((start, start+1+(i+1)%12, start+1+i))

    for sx in (-1, 1):
        for sz in (-1, 1):
            cx, cz = center + [sx*(width/2-.027), sz*(depth/2-.027)]
            for a in np.linspace(0, 2*np.pi, 5, endpoint=False):
                petal(cx+.004*np.cos(a), cz+.004*np.sin(a), .0028, .0028, [.57, .27, .23])
            petal(cx, cz, .0018, .0018, [.77, .59, .33])
            petal(cx-sx*.011, cz, .0045, .0018, [.42, .52, .38])
            petal(cx, cz-sz*.011, .0018, .0045, [.42, .52, .38])
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                     o3d.utility.Vector3iVector(faces))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()
    # 外围平面保持向上法线；浅凹中心使用曲面的实际平滑法线。
    normals = np.asarray(mesh.vertex_normals)
    for level, (_, height, _) in enumerate(profile):
        if height == .005:
            normals[level*count:(level+1)*count] = [0, 1, 0]
    normals[floor] = [0, 1, 0]
    # legacy Visualizer 的镜面参数作用于整个场景；托盘单独烘焙柔和釉光，
    # 保持陶土与桌布的哑光。中性白底色补偿暖光，曲面亮边和宽反光避免塑料感。
    body_count = floor+1
    body_normals = normals[:body_count]
    body_points = np.asarray(mesh.vertices)[:body_count]
    body_colors = np.asarray(mesh.vertex_colors)[:body_count]
    light = np.array([-.45, .80, -.40])
    light /= np.linalg.norm(light)
    view = np.array([.025, .39, -.95])
    view /= np.linalg.norm(view)
    halfway = light+view
    halfway /= np.linalg.norm(halfway)
    specular = np.maximum(body_normals @ halfway, 0)**22
    local = body_points[:, [0, 2]]-center
    window = np.exp(-((local[:, 0]+.010+.12*local[:, 1])/.007)**2)
    window *= np.exp(-(local[:, 1]/.13)**6)*np.clip(body_normals[:, 1], 0, 1)**6
    rim = np.exp(-((body_points[:, 1]-table_y-.0155)/.0018)**2)
    glaze = .10*specular + .055*window + .035*rim
    body_colors[:] = np.clip(body_colors*.94 + [0, .008, .022] + glaze[:, None], 0, .985)
    return mesh


def natural_wood_colors(x, z):
    """连续的浅原木颜色场：缓慢弯曲的生长纹、细纤维与低对比小木结。"""
    dx, dz = x-.29, z+.18
    knot = (dx/.032)**2+(dz/.014)**2
    warped = z+.008*np.sin(x*12)+.004*np.sin(x*29+z*7)
    phase = warped*690+1.4*np.sin(z*31+x*7)+3.5*np.exp(-knot*.45)
    grain = (.024*np.sin(phase)+.009*np.sin(phase*1.43+.6)
             +.006*np.sin(warped*1120+x*21)+.012*np.sin(z*62+x*4))
    pores = .04*np.exp(-knot*2.5)+.008*np.maximum(np.sin(phase), 0)**10
    colors = (np.array([.79, .69, .55]) + grain[..., None]*[1, .88, .64]
              - pores[..., None]*[1, .9, .7])
    return np.clip(colors, 0, 1)


def wood_surface_height(x, z):
    """微米级纤维起伏产生哑光明暗，留足桌布与托盘的高度间隙。"""
    warped = z+.008*np.sin(x*12)+.004*np.sin(x*29+z*7)
    roughness = (.00006*np.sin(warped*690+x*12)
                 +.000035*np.sin(warped*1120+x*31)
                 +.000025*np.sin(x*180+z*410))
    return .00025+roughness


def wood_table_edges(center, size, table_y):
    """桌沿沿用顶面的纹理坐标，并加入细微的厚度方向纹理。"""
    sx, sz = np.asarray(size)/2+.00005
    corners = np.array([[-sx, -sz], [sx, -sz], [sx, sz], [-sx, sz]])
    vertices, faces, colors = [], [], []
    columns, rows = 260, 9
    for index in range(4):
        xz = np.linspace(corners[index], corners[(index+1)%4], columns)+center
        yy = np.linspace(table_y-STUDIO_TABLE_THICKNESS, table_y+.00015, rows)
        xx, height = np.meshgrid(xz[:, 0], yy)
        zz = np.tile(xz[:, 1], (rows, 1))
        offset = len(vertices)
        vertices.extend(np.column_stack((xx.ravel(), height.ravel(), zz.ravel())))
        color = natural_wood_colors(xx-center[0], zz-center[1])
        layers = .90+.023*np.sin((height-table_y)*1300+xx*13)
        colors.extend(np.clip(color*layers[..., None]*[1.18, 1.05, .95], 0, 1).reshape(-1, 3))
        for row in range(rows-1):
            for col in range(columns-1):
                a = offset+row*columns+col
                faces.extend(((a, a+columns, a+1), (a+1, a+columns, a+columns+1)))
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                     o3d.utility.Vector3iVector(faces))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()
    return mesh


def cabinet_workbench(center, table_y):
    """略内收的箱式木柜；镜头只需展示上部，不添加桌腿。"""
    width, depth, height = .76, .56, .65
    top = table_y-STUDIO_TABLE_THICKNESS
    front = center[1]-depth/2
    geometries = []

    def block(size, corner, color):
        mesh = o3d.geometry.TriangleMesh.create_box(*size)
        mesh.translate(corner)
        mesh.paint_uniform_color(color)
        mesh.compute_vertex_normals()
        geometries.append(mesh)

    block((width, height, depth), [center[0]-width/2, top-height, front], [.67, .535, .375])
    # 桌板下方细窄暗缝强调厚度，柜体实体紧贴桌板。
    block((width+.002, .004, depth+.002),
          [center[0]-width/2-.001, top-.004, front-.001], [.43, .34, .235])

    def panel(cx, upper, w, h):
        block((w, h, .008), [cx-w/2, upper-h, front-.007], [.72, .595, .43])
        xx, yy = np.meshgrid(np.linspace(cx-w/2, cx+w/2, 140), np.linspace(upper-h, upper, 30))
        vertices = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, front-.0071)))
        rows, cols = xx.shape
        a = (np.arange(rows-1)[:, None]*cols+np.arange(cols-1)).ravel()
        triangles = np.concatenate((np.column_stack((a, a+cols, a+1)),
                                    np.column_stack((a+1, a+cols, a+cols+1))))
        surface = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                            o3d.utility.Vector3iVector(triangles))
        colors = natural_wood_colors(xx.ravel()-center[0], (yy.ravel()-top)*.65)
        # 竖直柜面受光较少，补偿亮度并保留桌面的暖木色，避免发灰。
        colors = np.clip((colors*[1.18, 1.09, .98]+[.035, .015, 0])*.88, 0, .99)
        surface.vertex_colors = o3d.utility.Vector3dVector(colors)
        surface.compute_vertex_normals()
        geometries.append(surface)

    # 上部宽抽屉、下部双门：用窄接缝组织柜面，避免过多装饰。
    panel(center[0], top-.012, width-.045, .105)
    for sign in (-1, 1):
        panel(center[0]+sign*(width-.042)/4, top-.13, (width-.054)/2, height-.15)
    handle_y = top-.068
    for dx in (-.055, .055):
        block((.008, .008, .014), [center[0]+dx-.004, handle_y-.004, front-.020], [.30, .27, .21])
    block((.126, .009, .009), [center[0]-.063, handle_y-.0045, front-.024], [.38, .33, .25])
    return geometries


def add_studio(vis, clay, table_top):
    """木桌、斜铺格纹布、空花纹托盘与转盘；均不参与雕刻或拾取。"""
    geometries = []
    x, _, z = clay.pose_scene[:3, 3]
    y = -table_top
    sx, sz = STUDIO_TABLE_SIZE
    table_z = z+STUDIO_TABLE_BACK_OFFSET
    slab = o3d.geometry.TriangleMesh.create_box(sx, STUDIO_TABLE_THICKNESS, sz)
    slab.translate([x - sx / 2, y - STUDIO_TABLE_THICKNESS, table_z - sz / 2])
    slab.paint_uniform_color([.68, .56, .42])
    slab.compute_vertex_normals()
    geometries.append(slab)

    # 适度采样即可承载木纹顶点色；避免桌面网格成为场景的主要开销。
    # 80×120 = 9,600 个顶点（约 18,700 个三角形），较原先 200×320
    # 的 64,000 个顶点和 127,000 个三角形减少约 85%；木纹仍由顶点色平滑插值。
    nx, nz = 80, 120
    xx, zz = np.meshgrid(np.linspace(x-sx/2, x+sx/2, nx), np.linspace(table_z-sz/2, table_z+sz/2, nz))
    heights = y+wood_surface_height(xx.ravel()-x, zz.ravel()-table_z)
    vertices = np.column_stack((xx.ravel(), heights, zz.ravel()))
    faces = []
    for row in range(nz-1):
        for col in range(nx-1):
            a = row*nx+col
            faces.extend(((a, a+nx, a+1), (a+1, a+nx, a+nx+1)))
    top = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
    # 顶点颜色烘焙柔和的转盘接触暗部；legacy renderer 没有实时阴影。
    radius = np.hypot(xx.ravel()-x, zz.ravel()-z)
    contact = .18*np.exp(-((radius/.155)**6))
    colors = natural_wood_colors(xx.ravel()-x, zz.ravel()-table_z) - contact[:, None]
    top.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))
    top.compute_vertex_normals()
    geometries.append(top)
    geometries.append(wood_table_edges(np.array([x, table_z]), (sx, sz), y))
    geometries.extend(cabinet_workbench(np.array([x, table_z]), y))

    cloth = gingham_cloth(np.array([x, z+.08]), y,
                          np.array([x, table_z]), (sx, sz))
    geometries.append(cloth)
    # 默认第一人称镜头中 -X 是右侧，长轴沿 Z，短边朝前。
    tray_center = np.array([x-.30, z+.035])
    geometries.append(decorative_tray(tray_center, y))
    # 在接触面烘焙窄而柔和的暗部，不改变全场光照或桌布格纹。
    for surface in (top, cloth):
        positions = np.asarray(surface.vertices)[:, [0, 2]]
        q = np.abs(positions-tray_center) - np.array([.105/2-.014, .255/2-.014])
        distance = (np.linalg.norm(np.maximum(q, 0), axis=1)
                    + np.minimum(np.max(q, axis=1), 0) - .014)
        contact = .14*np.exp(-(np.maximum(distance, 0)/.008)**2)
        np.asarray(surface.vertex_colors)[:] *= 1-contact[:, None]

    # 白色底座与哑光白盘面；盘顶与泥坯底面严格对齐。
    geometries.append(cylinder_y(.122, .016, [x, y+.008, z], [.78, .78, .76]))
    plate = cylinder_y(.142, .012, [x, y+.022, z], [.94, .935, .92])
    vertices = np.asarray(plate.vertices)
    distance = np.hypot(vertices[:, 0]-x, vertices[:, 2]-z)
    contact = .09*np.exp(-((distance / (clay.radius*1.1))**6))
    plate.vertex_colors = o3d.utility.Vector3dVector(
        np.clip(np.array([.94, .935, .92])[None, :] - contact[:, None], 0, 1))
    geometries.append(plate)
    # 低对比环线和少量径向刻度，表现陶艺转盘而非游戏底座。
    points, lines = [], []
    for radius in (.118, .135):
        start = len(points)
        for angle in np.linspace(0, 2*np.pi, 128, endpoint=False):
            points.append([x + radius*np.cos(angle), y+TURNTABLE_HEIGHT+.00015, z+radius*np.sin(angle)])
        lines.extend((start+i, start+(i+1)%128) for i in range(128))
    for angle in np.linspace(0, 2*np.pi, 24, endpoint=False):
        start = len(points)
        for radius in (.128, .134):
            points.append([x+radius*np.cos(angle), y+TURNTABLE_HEIGHT+.0002, z+radius*np.sin(angle)])
        lines.append((start, start+1))
    rings = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points), o3d.utility.Vector2iVector(lines))
    rings.paint_uniform_color([.74, .74, .72])
    geometries.append(rings)
    for geometry in geometries:
        vis.add_geometry(geometry, reset_bounding_box=False)
    return geometries

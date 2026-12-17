import ctypes
import os
import subprocess
import tempfile
import numpy as np


def _layout(shape, axes):
    """处理输入形状和归约轴，返回保留轴与归约轴。"""

    # 将 shape 转换为 Python 整数元组。
    shape = tuple(map(int, shape))

    # 输入张量的维度数量。
    n = len(shape)

    # 支持单个整数形式的归约轴，例如 axes=1。
    if isinstance(axes, (int, np.integer)):
        axes = (axes,)

    axes = tuple(map(int, axes))

    # 检查形状和轴编号是否合法。
    if any(d < 0 for d in shape) or any(a < -n or a >= n for a in axes):
        raise ValueError("Invalid shape or axis")

    # 将负数轴转换为正数轴，例如 -1 表示最后一个维度。
    reduced = tuple(a % n for a in axes)

    # 不允许重复归约同一个轴。
    if len(set(reduced)) != len(reduced):
        raise ValueError("Duplicate axes")

    # 找出所有不参与归约的轴，保持原始维度顺序。
    kept = tuple(i for i in range(n) if i not in reduced)

    return shape, kept, reduced


def render_reduce(shape, axes, op="sum", name="reduce"):
    """
    根据输入形状、归约轴和操作类型，动态生成 C 语言归约函数。
    """

    # 获取输入形状、保留轴和归约轴。
    shape, kept, reduced = _layout(shape, axes)

    # 本题只支持 sum 和 max 两种归约操作。
    if op not in ("sum", "max"):
        raise ValueError("Unsupported reduction")

    # =========================================
    # Step 1：生成行优先布局的扁平索引表达式
    # =========================================

    def offset(indices):
        # 行优先存储中，最后一个维度的步长为 1。
        stride = 1

        # 保存每个维度对应的索引表达式。
        terms = []

        # 从最后一个维度向前计算 stride。
        for i in reversed(indices):

            # 生成类似 r2 * 1、r1 * 4、r0 * 12 的字符串。
            terms.append(f"r{i} * {stride}")

            # 当前维度大小乘入 stride，
            # 得到前一个维度对应的步长。
            stride *= shape[i]

        # 将表达式恢复为正常轴顺序，并使用加号连接。
        # 如果所有轴都被归约，输出为标量，其索引为 0。
        return " + ".join(reversed(terms)) or "0"

    # =========================================
    # Step 2：生成 C 函数声明
    # =========================================

    # 使用列表逐行保存生成的 C 代码。
    # f-string 中的 {{ 表示输出一个普通左花括号。
    lines = [
        f"void {name}(float* restrict out, const float* restrict in) {{"
    ]

    # 函数体从第一级缩进开始。
    level = 1

    # =========================================
    # Step 3：定义代码输出辅助函数
    # =========================================

    def emit(line):
        # 按题目要求，每一级缩进使用两个空格。
        lines.append("  " * level + line)

    def open_loops(indices):
        # 允许修改外层函数中的缩进变量。
        nonlocal level

        # 为指定的每一个轴生成一层 for 循环。
        for i in indices:

            # 例如 for (int r0 = 0; r0 < 3; r0++) {
            emit(
                f"for (int r{i} = 0; r{i} < {shape[i]}; r{i}++) {{"
            )

            # 进入循环体，缩进增加一级。
            level += 1

    def close_loops(indices):
        nonlocal level

        # 每个循环都需要一个对应的右花括号。
        for _ in indices:

            # 先减少缩进，再输出右花括号。
            level -= 1
            emit("}")

    # =========================================
    # Step 4：生成外层输出循环
    # =========================================

    # 外层循环遍历所有需要保留的维度。
    # 每一次外层循环组合对应一个输出元素。
    open_loops(kept)

    # =========================================
    # Step 5：初始化累加器
    # =========================================

    # sum 的初始值为 0。
    # max 的初始值为负无穷，保证全负数输入也能正确处理。
    emit(
        "float acc = 0.0f;"
        if op == "sum"
        else "float acc = -INFINITY;"
    )

    # =========================================
    # Step 6：生成内部归约循环
    # =========================================

    # 按 axes 给出的顺序生成归约循环。
    open_loops(reduced)

    # 输入索引需要包含原始张量的所有维度。
    value = f"in[{offset(range(len(shape)))}]"

    # =========================================
    # Step 7：生成累加器更新语句
    # =========================================

    if op == "sum":
        # 求和归约。
        emit(f"acc = acc + {value};")
    else:
        # 最大值归约，使用 math.h 中的 fmaxf。
        emit(f"acc = fmaxf(acc, {value});")

    # =========================================
    # Step 8：关闭归约循环
    # =========================================

    close_loops(reduced)

    # =========================================
    # Step 9：将累加结果写入输出数组
    # =========================================

    # 输出索引只包含保留轴。
    # 使用输出张量自己的连续布局重新计算 stride。
    emit(f"out[{offset(kept)}] = acc;")

    # =========================================
    # Step 10：关闭外层循环和 C 函数
    # =========================================

    close_loops(kept)

    # 添加函数末尾的右花括号。
    lines.append("}")

    # 将所有代码行拼接成完整的 C 源代码。
    return "\n".join(lines)


def run_reduce(shape, axes, x, op="sum"):
    """
    生成 C 代码，编译为动态共享库，
    通过 ctypes 调用归约函数并返回 NumPy 数组。
    """

    # =========================================
    # Step 1：获取输入和输出的形状信息
    # =========================================

    shape, kept, reduced = _layout(shape, axes)

    # 将输入转换为连续存储的 float32 数组。
    # C 语言中的 float 对应 NumPy 的 float32。
    x = np.ascontiguousarray(
        x,
        dtype=np.float32
    ).reshape(shape)

    # 移除被归约的维度，得到输出形状。
    # 例如 shape=(2, 3, 4)，axes=(1,)。
    # 输出形状为 (2, 4)。
    out_shape = tuple(shape[i] for i in kept)

    # 分配连续的 float32 输出缓冲区。
    out = np.empty(out_shape, dtype=np.float32)

    # =========================================
    # Step 2：生成完整的 C 源代码
    # =========================================

    # math.h 提供 INFINITY 和 fmaxf。
    source = (
        "#include <math.h>\n"
        + render_reduce(shape, reduced, op)
    )

    # =========================================
    # Step 3：创建临时目录
    # =========================================

    # 临时目录用于保存 C 源文件和编译生成的共享库。
    # 离开 with 作用域后自动清理临时文件。
    with tempfile.TemporaryDirectory() as tmp:

        # C 源文件路径。
        src = os.path.join(tmp, "reduce.c")

        # 编译后的动态共享库路径。
        lib_path = os.path.join(tmp, "reduce.so")

        # 将生成的 C 代码写入文件。
        with open(src, "w", encoding="utf-8") as f:
            f.write(source)

        # =====================================
        # Step 4：调用 C 编译器
        # =====================================

        subprocess.run(
            [
                "cc",          # 调用系统 C 编译器
                "-O2",         # 启用二级编译优化
                "-shared",     # 生成动态共享库
                "-fPIC",       # 生成位置无关代码
                "-w",          # 关闭编译警告
                src,           # 输入 C 源文件
                "-o",          # 指定输出文件
                lib_path,      # 输出共享库路径
                "-lm",         # 链接数学库
            ],
            check=True
        )

        # =====================================
        # Step 5：通过 ctypes 加载共享库
        # =====================================

        lib = ctypes.CDLL(lib_path)

        # 获取生成的 C 函数 reduce。
        kernel = lib.reduce

        # C 函数声明为：
        # void reduce(float* restrict out,
        #             const float* restrict in)
        #
        # 两个参数均为内存指针。
        kernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p
        ]

        # C 函数返回类型是 void。
        kernel.restype = None

        # =====================================
        # Step 6：执行编译后的 C 函数
        # =====================================

        # 将 NumPy 数组的底层内存地址传递给 C 函数。
        # 注意参数顺序为输出指针在前，输入指针在后。
        kernel(
            out.ctypes.data_as(ctypes.c_void_p),
            x.ctypes.data_as(ctypes.c_void_p)
        )

    # C 函数已经直接将结果写入 out。
    return out
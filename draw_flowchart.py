from graphviz import Digraph

def generate_n2n_flowchart():
    # 初始化一个有向图
    # format='png' 表示输出为高清 PNG 图片，dpi=300 保证报告打印清晰
    dot = Digraph(comment='Neighbor2Neighbor Flowchart', format='png')
    dot.attr(rankdir='TB', dpi='300', size='8,8') # TB = Top to Bottom (从上到下排版)

    # ================= 1. 定义节点 (Nodes) =================
    # 原图
    dot.node('A', 'Original Noisy Image\n(y)', shape='box', style='filled', fillcolor='#DAE8FC', fontname='Arial')
    
    # 下采样器
    dot.node('B', 'Spatial Downsampling\n(2x2 Grid)', shape='ellipse', style='filled', fillcolor='#F5F5F5', fontname='Arial')

    # 两张子图
    dot.node('C1', 'Sub-image 1\ng1(y)', shape='box', style='filled', fillcolor='#FFF2CC', fontname='Arial')
    dot.node('C2', 'Sub-image 2\ng2(y)', shape='box', style='filled', fillcolor='#FFF2CC', fontname='Arial')

    # 生成器网络 (U-Net) - 标明共享权重
    dot.node('D1', 'U-Net Generator', shape='component', style='filled', fillcolor='#D5E8D4', fontname='Arial')
    dot.node('D2', 'U-Net Generator\n(Shared Weights)', shape='component', style='filled', fillcolor='#D5E8D4', fontname='Arial')

    # 去噪后的子图
    dot.node('E1', 'Denoised Sub-image 1\nf(g1(y))', shape='box', style='filled', fillcolor='#F8CECC', fontname='Arial')
    dot.node('E2', 'Denoised Sub-image 2\nf(g2(y))', shape='box', style='filled', fillcolor='#F8CECC', fontname='Arial')

    # 损失计算
    dot.node('F', 'Loss Calculation\nL_rec + \u03B3 * L_reg', shape='diamond', style='filled', fillcolor='#E1D5E7', fontname='Arial')

    # ================= 2. 连接边 (Edges) =================
    dot.edge('A', 'B')
    
    # 下采样分离
    dot.edge('B', 'C1')
    dot.edge('B', 'C2')

    # 输入网络
    dot.edge('C1', 'D1')
    dot.edge('C2', 'D2')

    # 网络输出
    dot.edge('D1', 'E1')
    dot.edge('D2', 'E2')

    # 计算 Loss 的指向线 (使用虚线表示信息传递进行对比)
    dot.edge('E1', 'F', label=' MSE vs ', style='dashed', fontname='Arial')
    dot.edge('C2', 'F', style='dashed')
    
    dot.edge('E2', 'F', label=' MSE vs ', style='dashed', fontname='Arial')
    dot.edge('C1', 'F', style='dashed')

    # ================= 3. 渲染并保存 =================
    # 这会在当前目录下生成一个名为 n2n_flowchart.png 的图片文件
    # view=True 表示生成后自动在电脑上打开它
    dot.render('n2n_flowchart', view=True, cleanup=True)
    print("流程图已成功生成并保存为 n2n_flowchart.png！")

if __name__ == '__main__':
    generate_n2n_flowchart()
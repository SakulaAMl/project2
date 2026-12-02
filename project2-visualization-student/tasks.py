"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    ax.contourf(xx,yy,#网格坐标矩阵，由np.meshgrid生成，每个预测值对应的行纵坐标
                region,#每个点的预测结果,数值矩阵
                alpha=0.3,#透明度
                cmap="Pastel1",#colormap（颜色映射表）：一条色带（最左边是深紫色，最右边是亮黄色）。把数字变成颜色
                vmin=0,vmax=2)#数值0对映色带的最左边，数值2对映色带的最右边
    scatter=ax.scatter(X[:,0],X[:,1],c=y,
                       edgecolor="black",
                       s=30,#点的大小size
                       cmap="tab10",
                       vmin=0,vmax=2)
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Predicted class regions & true samples")
    ax.legend(handles=scatter.legend_elements()[0],#图例用的原点，第二个元素是默认的文本标签0，1，2
              labels=['setosa', 'versicolor', 'virginica'],#指定图例每个条目的文字说明
              loc="upper left")#把图例放在哪


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    levels=np.linspace(0,1,21)##np.linspace坐标轴(起点, 终点, 点数)
    for k,name in enumerate(class_names):#enumerate同时拿到元素的索引和元素本身
        ax=axes[k]#子图数组，即把一张大图片分成三张子图
        prob_k=probabilities[...,k]#取出第k类的概率二维网格
        image=ax.contourf(xx,yy,
                          prob_k,
                          levels=levels,
                          cmap="viridis",
                          vmin=0,vmax=1)
        ax.set_title(f"p({name})")
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        ax.figure.colorbar(image, ax=ax, label="Predicted probability")#颜色标尺，什么颜色对应多大概率



# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    w2,w3,w4=model.coef_[0]
    b=model.intercept_[0]
    x2_range=np.linspace(X[:,0].min(),X[:,0].max(),15)#np.linspace(起点, 终点, 点数)
    x3_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    x2_grid, x3_grid = np.meshgrid(x2_range, x3_range)#把两个一维的坐标序列，两两配对，扩展成**二维网格矩阵**，让 x₂ 的每个值和 x₃ 的每个值都组合一次
    X4_grid=-(w2 * x2_grid + w3 * x3_grid + b) / w4#s = w2*x2 + w3*x3 + w4*x4 + b = 0
    ax.plot_surface(x2_grid,x3_grid,X4_grid,alpha=0.3,color="gray",edgecolor="none")#`plot_surface` 专门用来画三维曲面 / 平面
    ax.scatter(X[y==1,0],X[y==1,1],X[y==1,2],color="#ff7f0e",edgecolor="black",s=40,label="versicolor")
    ax.scatter(X[y==2, 0], X[y==2, 1], X[y==2, 2],color="#2ca02c", edgecolor="black", s=40, label="virginica")
    ax.set_xlabel("x₂ sepal width (cm)")
    ax.set_ylabel("x₃ petal length (cm)")
    ax.set_zlabel("x₄ petal width (cm)")
    ax.set_title("3D decision boundary (P=0.5)")
    ax.legend(loc="upper left")



# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    
    x2_range=np.linspace(X[:,0].min(),X[:,0].max(),11)
    x3_range=np.linspace(X[:,1].min(),X[:,1].max(),15)
    x4_range=np.linspace(X[:,2].min(),X[:,2].max(),11)

    x2_grid,x3_grid,x4_grid=np.meshgrid(x2_range,x3_range,x4_range,indexing="ij")
    probes=np.c_[x2_grid.ravel(),x3_grid.ravel(),x4_grid.ravel()]#（N，3）探针数组
    p=model.predict_proba(probes)
    p_virginica=p[:,1]
    scatter_probe=ax.scatter(
        probes[:,0],probes[:,1],probes[:,2],
        c=p_virginica,
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=18,
        alpha=0.8
    )
    ax.figure.colorbar(scatter_probe,ax=ax,label="p(virginica)")
    ax.scatter(
        X[y==1,0],X[y==1,1],X[y==1,2],#y是标签数组
        facecolor="none",#内部颜色为“无”
        edgecolor="#ff7f0e",
        linewidth=1.5,#“点的边框线条粗细”
        s=60,
        label="versicorlor"
    )
    ax.scatter(
        X[y==2,0],X[y==2,1],X[y==2,2],
        facecolor="none",
        edgecolor="#2ca02c",
        linewidth=1.5,
        s=60,
        label="virginica"
    )
    ax.set_xlabel("x2 sepal width(cm)")
    ax.set_ylabel("x3 petal length(cm)")
    ax.set_zlabel("x4 petal width(cm)")
    ax.set_title("p(virginica) on 3D probe grid")
    ax.legend(loc="upper left")



# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    w,b=state#state=(权重矩阵，偏置向量)
    scores=grid@w.T+b#线性得分，shape（N，3）
    predicted=scores.argmax(axis=1)#取得分最大的类别
    region=predicted.reshape(shape)#还原成二维网格
    ax.contourf(
        np.linspace(X[:,0].min(),X[:,0].max(),shape[1]),
        np.linspace(X[:,1].min(), X[:,1].max(), shape[0]),
        region,
        alpha=0.35,
        cmap="Pastel1",
        vmin=0, vmax=2
    )
    ax.scatter(
        X[:, 0], X[:, 1], c=y,
        edgecolor="black", s=20,
        cmap="tab10", vmin=0, vmax=2
    )
    ax.set_xlabel("petal length(cm)")
    ax.set_ylabel("petal width(cm)")
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.


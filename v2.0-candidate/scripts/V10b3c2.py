"""V10b-3c-2. Python / Matplotlib, nature-figure QA. Run with V10b3c1.py beside it."""
from V10b3c1 import *
import sys,subprocess
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
from audit_panel_alignment import require_matplotlib_panel_alignment
import pymupdf
mpl.rcParams.update({'pdf.fonttype':42,'font.size':7,'axes.unicode_minus':True})
fonts=[FontProperties(fname=os.environ.get(k,'/System/Library/Fonts/STHeiti '+w+'.ttc')) for k,w in [('FONT','Light'),('BOLD','Medium')]]
navy='#15384C';teal='#036A64';gray='#485F71';orange='#9C4812'
styles=dict(Adequacy=('充足','#C7E7E0',teal),Moderation=('适量','#E1DCF3','#564A87'),
 Restriction=('限制','#D1E3F6','#1E5886'),Review=('待判','#F9E4C7',orange),Alcohol=('酒类','#E7EAED',gray))
def text(x,y,s,size=7,c=navy,b=False,align='left'):
    fig.text(x/510,1-y/658,str(s),va='center',ha=align,fontproperties=fonts[int(b)],fontsize=size,color=c)
def box(x,y,w,h,c):
    fig.add_artist(Rectangle((x/510,1-(y+h)/658),w/510,h/658,transform=fig.transFigure,color=c,lw=0,zorder=-1))
def start(no,title,sub):
    global fig
    fig=plt.figure(figsize=(510/72,658/72))
    text(15,15,'MAOD    /    v2.0-candidate     '+no,7,teal,True)
    text(495,15,'日志精度预览' if preview else '服务器汇总数据',7,gray,False,'right')
    text(15,36,title,13,navy,True)
    text(15,55,sub,7.35,gray)
def audit(pdf):
    for program,args in [('audit_pdf_text.py',['--min-pt','5']),('audit_figure_collisions.py',
        ['--json-out',str(pdf)+'.json','--overlay-pdf',str(pdf)+'.overlay.pdf'])]:
        log=subprocess.run([sys.executable,str(skill/program),str(pdf)]+args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        Path(str(pdf)+'.'+program+'.txt').write_bytes(log.stdout)
        check(log.returncode==0 and b'verdict: PASS' in log.stdout,program+' '+pdf.name+' '+log.stdout.decode()[:600])
def save(stem):
    require_matplotlib_panel_alignment(fig,json_out=out/(stem+'.alignment.json'),strict=True)
    pdf=out/(stem+'.pdf')
    fig.savefig(pdf)
    plt.close(fig)
    audit(pdf)
    with pymupdf.open(pdf) as doc:
        for dpi,suffix in [(600,''),(120,'_preview')]:
            doc[0].get_pixmap(dpi=dpi).save(out/(stem+suffix+'.png'))
    print(stem,'PASS',flush=True)
    pages.append(pdf)

def matrix():
    start('01','八器官的 72 项候选分类','按器官与食物组计数。空白表示未进入该器官的综合名单。候选分类仍待确认。')
    ax=fig.add_axes([0,0,1,1]);ax.axis('off')
    box(15,68,480,20,navy);text(20,78,'食物组',8,'white',True)
    names=list(dict.fromkeys(r['food_cn'] for r in rows))
    foods=sorted(names,key=lambda f:(f in ['葡萄酒','啤酒'],-sum(r['food_cn']==f for r in rows)))
    check(len(foods)==26,'Food count')
    for j,o in enumerate(ORG):text(118+j*50,78,cn[o],7.5,'white',True,'center')
    dataset=[]
    for i,f in enumerate(foods):
        y=89+i*16.7
        box(15,y,480,16.2,'#F2F6F8' if i%2==0 else '#FAFBFC')
        text(20,y+8,f,7.2)
        for j,o in enumerate(ORG):
            matches=[r for r in rows if r['organ']==o and r['food_cn']==f]
            if not matches:continue
            r,=matches
            label,fill,c=styles[r['proposal']];x=118+j*50
            box(x-24.4,y,48.8,16.2,fill)
            text(x,y+8,label,7.2,c,True,'center')
            dataset.append(r)
    box(15,525,480,20,'#DAEEEC');text(20,535,'已提议 / 入选',7.3,teal,True)
    for j,r in enumerate(counts):text(118+j*50,535,f"{r['proposed']} / {r['n']}",7.6,teal,True,'center')
    for i,(label,fill,c) in enumerate(styles.values()):
        x=15+i*96
        box(x,559,12,12,fill);text(x+16,565,label+'  '+str([23,9,17,12,11][i]),7.6,c,True)
    text(15,590,'61 项非酒精组合中，49 项已有分类建议，12 项仍待判。酒类 11 项单列。',8,navy,True)
    text(15,611,'肝脏低脂乳制品暂列充足型。其余七个器官中，33 项只完成了简表初判。',7.4,gray)
    text(15,633,'分类表示器官年龄差的关联形态，不能用于推断饮食干预效果。',7.1,gray)
    (out/'Fig1.csv').write_bytes(encode(dataset))
    save('Fig1')

def change():
    start('03','旧版 42 项保留组分均有候选分类，另有 7 项重新提出分类','每格代表一项机器学习入选组合。旧版已计分与新版分类建议分开统计。')
    ax=fig.add_axes([0,0,1,1]);ax.axis('off')
    for i,(lab,col) in enumerate(zip(['旧版保留 42','重新提议 7','待判 12','酒类 11'],['#497289',teal,'#E3AA66','#D9E0E5'])):
        box(17+i*118,75,12,10,col);text(34+i*118,80,lab,7.6)
    for x,s in [(16,'器官'),(84,'入选组合'),(363,'旧版计分'),(433,'新版提议')]:text(x,109,s,7.5,gray,True)
    for i,r in enumerate(counts):
        y=134+i*28
        text(16,y,cn[r['organ']],8,navy,True)
        a=[x for x in rows if x['organ']==r['organ']]
        j=0
        for k,col in zip(['continued','reopened','open','alcohol'],['#497289',teal,'#E3AA66','#D9E0E5']):
            for _ in range(sum(z['transition']==k for z in a)):
                box(84+j*25,y-7,22,14,col);j+=1
        text(378,y,r['v1'],9,navy,True,'center');text(449,y,r['proposed'],9,teal,True,'center')
    text(15,364,'7 项重新提出分类的组合',10,navy,True)
    box(15,380,480,20,navy)
    for x,s in zip([22,112,220,371],['器官','食物组','旧版未计分原因','新版建议']):text(x,390,s,7.7,'white',True)
    for j,r in enumerate(x for x in rows if x['transition']=='reopened'):
        y=401+j*26
        box(15,y,480,25,'#EFF6F6' if j%2==0 else '#F8FAFB')
        for x,s in zip([22,112,220,371],[r['organ_cn'],r['food_cn'],'适量型得分区间未定' if r['v1_code']=='no_window' else '分类方向未定',styles[r['proposal']][0]+'型'+('（暂定）' if r['organ']=='liver' else '')]):
            text(x,y+12,s,7.8,teal if x==371 else navy,x==371)
    text(15,605,'旧版未计分的 19 项非酒精组合中，另有 12 项尚待判读，详见图 2。',7.5)
    text(15,627,'此处比较分类进度。新版尚未确定个人分值或最终组分，不能据此比较预测性能。',7.1,gray)
    (out/'Fig3.csv').write_bytes(encode(rows))
    save('Fig3')

def grid(items,stem,page=0):
    main=not page
    start('02' if main else 'S'+str(page), '12 项待判食物的等级效应与 95% 置信区间' if main else
          '非酒精候选食物的等级效应    '+str(page)+' / 6',
          '纵轴为相对 G1 的器官年龄差回归系数，横轴为摄入等级。各面板使用相同纵轴尺度。')
    axes=fig.subplots(4,3,squeeze=False)
    fig.subplots_adjust(left=.081,right=.972,bottom=.121,top=.842,wspace=.33,hspace=.56)
    source=[]
    for i,ax in enumerate(axes.flat):
        if i>=len(items):
            ax.set_visible(False);continue
        r=items[i];g=group[key(r)];source.extend(g)
        x=[int(v['grade']) for v in g];y=[float(v['beta_vs_G1']) for v in g]
        ink=orange if main else styles[r['proposal']][2]
        ax.set_ylim(-limit,limit);ax.set_xlim(.62,len(x)+.38)
        ax.set_xticks(x,['G'+str(j) for j in x])
        ax.set_yticks([-tick,0,tick])
        ax.tick_params(length=0,pad=3,labelsize=6.3,colors=gray)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.axhline(0,ls=(0,(3,3)),lw=.65,color='#8499A5')
        ax.plot(x,y,color='#9EAFB9',lw=.85,zorder=2)
        ax.scatter([1],[0],s=18,facecolors='white',edgecolors=navy,lw=.95,zorder=4)
        for j,v in enumerate(g[1:],1):
            if v['ci_low_vs_G1']!='':
                lo,hi=[float(v[k+'_vs_G1']) for k in ('ci_low','ci_high')]
                ax.errorbar(x[j],y[j],yerr=[[y[j]-lo],[hi-y[j]]],fmt='o',ms=3.6,color=ink,
                            elinewidth=1.05,capsize=2.5,capthick=1,zorder=4)
            else:ax.scatter([x[j]],[y[j]],marker='x',s=16,color=ink,lw=1,zorder=4)
        ax.set_title(chr(97+i)+'   '+r['organ_cn']+'  /  '+r['food_cn'],loc='left',fontproperties=fonts[1],fontsize=7.6,color=navy,pad=5)
    text(16,603,'空心点为 G1 参照，系数固定为 0，不估计自身区间。实心点与竖线为 Model 2 的估计值和名义 95% CI。',7.2)
    text(16,621,'折线仅连接离散等级。摄入等级的实际间距可不同，不能按连续剂量曲线解读。',7.1,gray)
    text(16,639,'叉号仅显示点估计，日志未提供该项区间。' if preview and not main else
         '五套插补采用 Rubin 法合并。结果来自开发队列，未按筛选过程调整区间。',7.1,gray)
    (out/(stem+'.csv')).write_bytes(encode(source))
    save(stem)

def run():
    global preview,out,rows,counts,cn,group,skill,limit,tick,pages
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--destination',type=Path,required=True)
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args();os.umask(0o077)
    src=args.input.resolve();preview=args.preview
    a=json.loads(read(src/'audit.json'))
    check((preview and a['step']=='log_preview') or (not preview and a['step']=='V10b-3c-1' and
        a['status']=='PASSED' and a['version']==V and a['history_sha256']==OLD and a['sources'] and
        a['script_sha256']==sha(Path(__file__).with_name('V10b3c1.py').read_bytes())),'Source')
    for fn,h in a['hashes'].items():check(Path(fn).name==fn and sha(read(src/fn))==h,fn)
    rows=decode(read(src/'master_72.csv'));grades=decode(read(src/'grades.csv'))
    idx=index(rows,72);check(len(grades)==291,'Grade total')
    counts=summarize(rows);cn={r['organ']:r['organ_cn'] for r in rows}
    eligible=[r for r in rows if r['proposal']!='Alcohol']
    pending=[r for r in eligible if r['proposal']=='Review']
    check(len(eligible)==61 and len(pending)==12 and len(set(r['food_cn'] for r in rows))==26,'Totals')
    group={};missing=0;extent=0
    for r in eligible:
        g=sorted([dict(x,organ_cn=r['organ_cn'],food_cn=r['food_cn'],proposal=r['proposal']) for x in grades if key(x)==key(r)],key=lambda x:int(x['grade']))
        check([int(x['grade']) for x in g]==list(range(1,len(g)+1)) and 2<=len(g)<=5,'Sequence')
        for i,x in enumerate(g):
            b=float(x['beta_vs_G1']);lo=x['ci_low_vs_G1'];hi=x['ci_high_vs_G1']
            check(math.isfinite(b),'Beta')
            extent=max(extent,abs(b))
            if not i:check(b==0 and lo==hi=='','G1')
            elif lo==hi=='':
                check(preview and r['basis']=='brief33' and r['proposal']!='Review','CI missing')
                missing+=1
            else:
                check(-math.inf<float(lo)<=b<=float(hi)<math.inf,'Invalid CI')
                extent=max(extent,abs(float(lo)),abs(float(hi)))
        group[key(r)]=g
    limit=max(.18,math.ceil(extent*110)/100)
    tick=math.floor(limit*.85*20)/20
    skill=Path(sys.modules['audit_panel_alignment'].__file__).parent
    out=Path(tempfile.mkdtemp(prefix='preview_' if preview else 'V10b3c2_',dir=args.destination.resolve()))
    print('Output',out,flush=True)
    pages=[]
    matrix();grid(pending,'Fig2');change()
    for i,(left,right) in enumerate([(0,12),(12,24),(24,36),(36,48),(48,57),(57,61)],1):
        grid(eligible[left:right],'Supp'+str(i),i)
    with pymupdf.open() as doc:
        for path in pages:
            with pymupdf.open(path) as pdf:doc.insert_pdf(pdf)
        doc.save(out/'MAOD.pdf')
    audit(out/'MAOD.pdf')
    report=dict(status='PREVIEW' if preview else 'PASSED',step='V10b-3c-2',script=sha(Path(__file__).read_bytes()),
                prior=sha(read(src/'audit.json')),missing_nonref_ci=missing,
                pending_grades=sum(len(group[key(r)]) for r in pending),supplementary_grades=sum(map(len,group.values())),
                pages=len(pages),hashes={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()})
    (out/'audit.json').write_text(json.dumps(report,indent=2))
    print('V10b-3c-2',report['status'],'Missing CI',missing)
if __name__=='__main__':run()

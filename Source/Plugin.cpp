#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;

struct P { const char* id; const char* name; float lo, hi, def; const char* unit; };
static const P knobs[] = {
 {"speed","Retune",0,100,15," ms"},{"flex","Flex",0,100,100," %"},{"human","Humanize",0,100,50," %"},
 {"cth","Threshold",-60,0,-18," dB"},{"ratio","Ratio",1,20,3,":1"},{"att","Attack",0.1f,100,10," ms"},{"rel","Release",10,1000,100," ms"},
 {"low","Low",-12,12,0," dB"},{"mid","Mid",-12,12,2," dB"},{"high","High",-12,12,1," dB"},
 {"dth","Threshold",-60,0,-30," dB"},{"dred","Reduction",0,24,12," dB"},
 {"rmix","Mix",0,100,18," %"},{"decay","Decay",0.2f,6,1.8f," s"},{"pre","Pre-Delay",0,200,20," ms"},
 {"dmix","Mix",0,100,22," %"},{"fb","Feedback",0,90,30," %"},
 {"gain","Gain",-24,24,0," dB"}};

static AudioProcessorValueTreeState::ParameterLayout layout() {
  AudioProcessorValueTreeState::ParameterLayout l;
  for (auto& k : knobs) l.add(std::make_unique<AudioParameterFloat>(ParameterID{k.id,1}, k.name, NormalisableRange<float>(k.lo,k.hi,0.1f), k.def));
  l.add(std::make_unique<AudioParameterChoice>(ParameterID{"key",1},"Key",StringArray{"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"},0));
  l.add(std::make_unique<AudioParameterChoice>(ParameterID{"scale",1},"Scale",StringArray{"Major","Minor","Chromatic"},0));
  l.add(std::make_unique<AudioParameterChoice>(ParameterID{"time",1},"Time",StringArray{"1/4","1/8","1/16"},1));
  l.add(std::make_unique<AudioParameterBool>(ParameterID{"tune",1},"Tune On",true));
  l.add(std::make_unique<AudioParameterBool>(ParameterID{"lim",1},"Limiter",true));
  l.add(std::make_unique<AudioParameterBool>(ParameterID{"power",1},"Power",true));
  return l;
}

struct Proc : AudioProcessor {
  AudioProcessorValueTreeState s{*this,nullptr,"state",layout()};
  std::atomic<float> note{-1.0f}, level{0.0f};
  double sr = 44100; float hist[2048]{}, frame[2048]{}; int hp = 0, count = 0;
  float period = 200, win = 800, phase = 0, target = 0, shift = 0, env = 0;
  using DL = dsp::DelayLine<float, dsp::DelayLineInterpolationTypes::Linear>;
  DL tuner{32768}, pre{96000}, echo{768000};
  dsp::Compressor<float> comp; dsp::Reverb verb; dsp::Limiter<float> limiter;
  using F = dsp::ProcessorDuplicator<dsp::IIR::Filter<float>, dsp::IIR::Coefficients<float>>;
  F low, mid, high; dsp::LinkwitzRileyFilter<float> split;
  AudioBuffer<float> wet;

  Proc() : AudioProcessor(BusesProperties().withInput("In",AudioChannelSet::stereo()).withOutput("Out",AudioChannelSet::stereo())) {}
  float v(const char* id) const { return s.getRawParameterValue(id)->load(); }
  bool isBusesLayoutSupported(const BusesLayout& b) const override {
    return b.getMainInputChannelSet()==AudioChannelSet::stereo() && b.getMainOutputChannelSet()==AudioChannelSet::stereo(); }
  void eq() {
    using C = dsp::IIR::ArrayCoefficients<float>;
    *low.state  = C::makeLowShelf(sr,200,0.7f,Decibels::decibelsToGain(v("low")));
    *mid.state  = C::makePeakFilter(sr,1500,0.8f,Decibels::decibelsToGain(v("mid")));
    *high.state = C::makeHighShelf(sr,6000,0.7f,Decibels::decibelsToGain(v("high")));
  }
  void prepareToPlay(double rate, int n) override {
    sr = rate; dsp::ProcessSpec sp{rate,(uint32)n,2};
    tuner.prepare(sp); pre.prepare(sp); echo.prepare(sp); comp.prepare(sp); verb.prepare(sp); limiter.prepare(sp); split.prepare(sp);
    eq(); low.prepare(sp); mid.prepare(sp); high.prepare(sp);
    split.setCutoffFrequency(5500); wet.setSize(2,n);
  }
  void releaseResources() override {}

  // Deteccion de tono (YIN simplificado)
  void detect() {
    for (int i=0;i<2048;++i) frame[i]=hist[(hp+i)&2047];
    int minT = int(sr/1000), maxT = jmin(1023,int(sr/70));
    float sum=0; int best=0; float prev=1, energy=0;
    for (int i=0;i<1024;++i) energy+=frame[i]*frame[i];
    if (energy > 0.05f) for (int t=1;t<=maxT;++t) {
      float d=0; for (int i=0;i<1024;++i){ float x=frame[i]-frame[i+t]; d+=x*x; }
      sum+=d; float c = sum>0 ? d*t/sum : 1;
      if (best && c>prev) break;
      if (t>minT && c<0.15f) best=t;
      prev=c;
    }
    if (!best) { target=0; note=-1; return; }
    period=(float)best;
    float midi = 69+12*std::log2(float(sr)/period/440.0f);
    int key=(int)v("key"), sc=(int)v("scale"); float goal=std::round(midi), dist=99;
    static const int masks[] = {0xAB5, 0x5AD, 0xFFF};
    for (int n=int(midi)-2;n<=int(midi)+3;++n)
      if ((masks[sc] >> ((n-key+120)%12)) & 1) if (std::abs(n-midi)<dist) { dist=std::abs(n-midi); goal=(float)n; }
    float amount = 1.0f;
    float flex=v("flex")/100;           // Flex: deja libres las notas lejanas
    if (dist > 0.5f-0.25f*flex) amount -= 0.4f*flex;
    amount *= 1.0f-0.5f*(v("human")/100)*(dist<0.2f ? 1.0f : 0.3f);
    target=(goal-midi)*amount; note=midi+shift;
  }

  void processBlock(AudioBuffer<float>& b, MidiBuffer&) override {
    ScopedNoDenormals nd; int N=b.getNumSamples(); if (b.getNumChannels()<2) return;
    if (v("power")<0.5f) { level=b.getMagnitude(0,N); note=-1; return; }
    bool on=v("tune")>0.5f;
    float ms=v("speed"), k = 1-std::exp(-1.0f/float(sr*jmax(1.0f,ms)*0.001f));
    for (int i=0;i<N;++i) {
      hist[hp]=0.5f*(b.getSample(0,i)+b.getSample(1,i)); hp=(hp+1)&2047;
      if (++count>=512) { count=0; detect(); }
      shift += k*((on?target:0)-shift);
      // ventana = 4 periodos, para que las dos lecturas queden en fase
      win += 0.001f*(jlimit(256.0f,8000.0f,4*period)-win);
      phase += (1-std::pow(2.0f,shift/12))/win; phase -= std::floor(phase);
      float p2=std::fmod(phase+0.5f,1.0f), g=square(std::sin(MathConstants<float>::pi*phase));
      for (int c=0;c<2;++c) {
        tuner.pushSample(c,b.getSample(c,i));
        float a=tuner.popSample(c,2+phase*win,false), z=tuner.popSample(c,2+p2*win,true);
        if (on) b.setSample(c,i,a*g+z*(1-g));
      }
    }
    comp.setThreshold(v("cth")); comp.setRatio(v("ratio")); comp.setAttack(v("att")); comp.setRelease(v("rel"));
    dsp::AudioBlock<float> blk(b); dsp::ProcessContextReplacing<float> ctx(blk);
    comp.process(ctx); eq(); low.process(ctx); mid.process(ctx); high.process(ctx);
    // De-esser
    float th=Decibels::decibelsToGain(v("dth")), maxRed=Decibels::decibelsToGain(-v("dred"));
    float decayK=std::exp(-1.0f/float(sr*0.05));
    for (int i=0;i<N;++i) {
      float lo[2],hi[2];
      for (int c=0;c<2;++c) split.processSample(c,b.getSample(c,i),lo[c],hi[c]);
      env=jmax(std::abs(hi[0]),std::abs(hi[1]),env*decayK);
      float g = env>th ? jmax(maxRed,th/env) : 1.0f;
      for (int c=0;c<2;++c) b.setSample(c,i,lo[c]+hi[c]*g);
    }
    // Reverb en paralelo con pre-delay
    wet.setSize(2,N,false,false,true);
    float pd=float(v("pre")*0.001*sr);
    for (int c=0;c<2;++c) for (int i=0;i<N;++i) { pre.pushSample(c,b.getSample(c,i)); wet.setSample(c,i,pre.popSample(c,pd)); }
    Reverb::Parameters rp; rp.roomSize=jlimit(0.0f,0.95f,0.3f+v("decay")*0.11f); rp.damping=0.5f; rp.wetLevel=1; rp.dryLevel=0;
    verb.setParameters(rp);
    dsp::AudioBlock<float> wb(wet); verb.process(dsp::ProcessContextReplacing<float>(wb));
    // Delay sincronizado al tempo
    double bpm=120; if (auto* ph=getPlayHead()) if (auto pos=ph->getPosition()) bpm=pos->getBpm().orFallback(120.0);
    static const double beats[]={1.0,0.5,0.25};
    float dt=(float)jmin(767000.0, sr*60.0/jmax(20.0,bpm)*beats[(int)v("time")]);
    float rm=v("rmix")/100, dm=v("dmix")/100, fb=v("fb")/100;
    for (int c=0;c<2;++c) for (int i=0;i<N;++i) {
      float x=b.getSample(c,i), d=echo.popSample(c,dt);
      echo.pushSample(c,x+d*fb);
      b.setSample(c,i,x+d*dm+wet.getSample(c,i)*rm);
    }
    b.applyGain(Decibels::decibelsToGain(v("gain")));
    if (v("lim")>0.5f) { limiter.setThreshold(-0.5f); limiter.setRelease(80); limiter.process(ctx); }
    level=b.getMagnitude(0,N);
  }
  AudioProcessorEditor* createEditor() override;
  bool hasEditor() const override { return true; }
  const String getName() const override { return "Vocal Pro Mix"; }
  bool acceptsMidi() const override { return false; }
  bool producesMidi() const override { return false; }
  double getTailLengthSeconds() const override { return 6; }
  int getNumPrograms() override { return 1; }
  int getCurrentProgram() override { return 0; }
  void setCurrentProgram(int) override {}
  const String getProgramName(int) override { return {}; }
  void changeProgramName(int,const String&) override {}
  void getStateInformation(MemoryBlock& m) override { if (auto x=s.copyState().createXml()) copyXmlToBinary(*x,m); }
  void setStateInformation(const void* d,int n) override { if (auto x=getXmlFromBinary(d,n)) s.replaceState(ValueTree::fromXml(*x)); }
};


struct Look : LookAndFeel_V4 {
  void drawRotarySlider(Graphics& g,int x,int y,int w,int h,float pos,float a0,float a1,Slider&) override {
    auto r=Rectangle<int>(x,y,w,h).toFloat().reduced(3); auto c=r.getCentre(); float R=r.getWidth()/2, a=a0+pos*(a1-a0);
    g.setGradientFill(ColourGradient(Colour(0xff39435a),c.x,r.getY(),Colour(0xff080a10),c.x,r.getBottom(),false));
    g.fillEllipse(r.reduced(R*0.18f));
    auto arc=[&](float to,Colour col,float t){ Path p; p.addCentredArc(c.x,c.y,R-3,R-3,0,a0,to,true); g.setColour(col); g.strokePath(p,PathStrokeType(t)); };
    arc(a1,Colour(0xff0a0d14),R*0.1f+3); arc(a,Colour(0x401ea7ff),R*0.1f+7); arc(a,Colour(0xff38b6ff),R*0.07f+2);
    g.setColour(Colour(0xffcfe9ff)); g.drawLine({c.getPointOnCircumference(R*0.35f,a),c.getPointOnCircumference(R*0.6f,a)},3);
  }
  void drawToggleButton(Graphics& g,ToggleButton& b,bool,bool) override {
    auto r=b.getLocalBounds().toFloat(); bool on=b.getToggleState();
    if (b.getComponentID()=="power") {
      g.setColour(on?Colour(0xffc8d4ee):Colour(0xff4a5268)); Path p; auto c=r.getCentre();
      p.addCentredArc(c.x,c.y,20,20,0,0.6f,5.68f,true); g.strokePath(p,PathStrokeType(5)); g.fillRect(c.x-2.5f,c.y-25,5.0f,22.0f); return; }
    g.setColour(on?Colour(0xff1496ff):Colour(0xff333b4d)); g.fillRoundedRectangle(r,r.getHeight()/2);
    g.setColour(on?Colour(0xff0b1220):Colour(0xff9aa4ba));
    float d=r.getHeight()-8; g.fillEllipse(on?r.getRight()-d-4:4,4,d,d);
    if (b.getWidth()>100) { g.setColour(Colours::white); g.setFont(FontOptions(28.0f,Font::bold)); g.drawText(on?"ON":"OFF",on?20:65,0,70,b.getHeight(),Justification::centred); }
  }
};

struct K { const char* id; int x,y,r; const char* label; };
static const K ui[] = {
 {"speed",553,280,135,""},{"flex",842,185,54,"Flex-Tune"},{"human",842,352,52,"Humanize"},
 {"cth",146,603,45,"Threshold"},{"ratio",65,730,30,"Ratio"},{"att",146,730,30,"Attack"},{"rel",227,730,30,"Release"},
 {"low",361,733,32,"Low"},{"mid",461,733,32,"Mid"},{"high",560,733,32,"High"},
 {"dth",735,603,45,"Threshold"},{"dred",735,733,32,"Reduction"},
 {"rmix",914,723,30,"Mix"},{"decay",1007,723,30,"Decay"},{"pre",1100,723,30,"Pre-Delay"},
 {"dmix",1310,603,43,"Mix"},{"dmix",1229,724,29,"Mix"},{"time",1313,724,29,"Time"},{"fb",1393,724,29,"Feedback"},
 {"gain",1554,612,49,"Gain"}};

struct Canvas : Component, Timer {
  Proc& p; Look look; OwnedArray<Slider> sl; OwnedArray<AudioProcessorValueTreeState::SliderAttachment> sa;
  ComboBox key, scale; ToggleButton tune, lim, power; TextButton prev{"<"}, next{">"}, save{"Save"}, load{"Load"}, gear{"SET"};
  std::unique_ptr<AudioProcessorValueTreeState::ComboBoxAttachment> ka, ca;
  std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> ua, la, pa;
  std::unique_ptr<FileChooser> fc; std::array<float,210> trace; float meter=0; int preset=0; String presetName{"Vocal Moderno"};

  Canvas(Proc& pr) : p(pr) {
    trace.fill(-1); setLookAndFeel(&look);
    look.setColour(ComboBox::backgroundColourId,Colour(0xff141a27)); look.setColour(TextButton::buttonColourId,Colour(0xff222a3b));
    for (auto& k : ui) { auto* x=sl.add(new Slider(Slider::RotaryHorizontalVerticalDrag,Slider::NoTextBox));
      x->setBounds(k.x-k.r,k.y-k.r,2*k.r,2*k.r); addAndMakeVisible(x);
      sa.add(new AudioProcessorValueTreeState::SliderAttachment(p.s,k.id,*x)); }
    auto add=[this](Component& c,int x,int y,int w,int h){ addAndMakeVisible(c); c.setBounds(x,y,w,h); };
    add(key,146,304,174,45); add(scale,146,367,174,45);
    key.addItemList(p.s.getParameter("key")->getAllValueStrings(),1); scale.addItemList(p.s.getParameter("scale")->getAllValueStrings(),1);
    ka=std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(p.s,"key",key);
    ca=std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(p.s,"scale",scale);
    add(tune,111,211,150,59); add(lim,1594,787,50,28); add(power,1583,22,62,60); power.setComponentID("power");
    ua=std::make_unique<AudioProcessorValueTreeState::ButtonAttachment>(p.s,"tune",tune);
    la=std::make_unique<AudioProcessorValueTreeState::ButtonAttachment>(p.s,"lim",lim);
    pa=std::make_unique<AudioProcessorValueTreeState::ButtonAttachment>(p.s,"power",power);
    add(prev,520,23,88,56); add(next,996,23,97,56); add(save,1116,23,112,56); add(load,1249,23,112,56); add(gear,1481,22,78,62);
    prev.onClick=[this]{ apply((preset+2)%3); }; next.onClick=[this]{ apply((preset+1)%3); };
    save.onClick=[this]{ file(true); }; load.onClick=[this]{ file(false); };
    gear.onClick=[this]{ PopupMenu m; m.addItem("Restablecer preset",[this]{ apply(preset); }); m.showMenuAsync(PopupMenu::Options().withTargetComponent(gear)); };
    setSize(1672,941); startTimerHz(30);
  }
  ~Canvas() override { setLookAndFeel(nullptr); }
  void set(const char* id,float value) { auto* a=p.s.getParameter(id); a->setValueNotifyingHost(a->convertTo0to1(value)); }
  void apply(int n) {
    preset=n; presetName=StringArray{"Vocal Moderno","Vocal Natural","Tune Duro"}[n];
    for (auto& k : knobs) set(k.id,k.def);
    if (n==1) { set("speed",45); set("human",70); set("rmix",12); set("dmix",8); }
    if (n==2) { set("speed",0); set("flex",0); set("human",0); }
  }
  void file(bool saving) {
    fc=std::make_unique<FileChooser>("Preset",File::getSpecialLocation(File::userDocumentsDirectory),"*.vpm");
    fc->launchAsync(FileBrowserComponent::canSelectFiles|(saving?FileBrowserComponent::saveMode:FileBrowserComponent::openMode),[this,saving](const FileChooser& c){
      auto f=c.getResult(); if (f==File()) return;
      if (saving) { if (auto x=p.s.copyState().createXml()) x->writeTo(f.withFileExtension("vpm")); }
      else if (auto x=parseXML(f)) p.s.replaceState(ValueTree::fromXml(*x));
      presetName=f.getFileNameWithoutExtension(); });
  }
  void timerCallback() override {
    std::rotate(trace.begin(),trace.begin()+1,trace.end()); trace.back()=p.note.load();
    meter=jmax(p.level.load(),meter*0.85f); repaint();
  }
  static void text(Graphics& g,const String& t,int cx,int cy,float size,Colour c=Colour(0xffdbe4f5),int style=Font::plain) {
    g.setColour(c); g.setFont(FontOptions(size,style)); g.drawText(t,cx-250,cy-30,500,60,Justification::centred); }
  static void box(Graphics& g,Rectangle<float> r,Colour border,Colour fill=Colour(0xff181e2b)) {
    g.setGradientFill(ColourGradient(fill.brighter(0.08f),r.getX(),r.getY(),fill.darker(0.3f),r.getX(),r.getBottom(),false));
    g.fillRoundedRectangle(r,12); g.setColour(border.withAlpha(0.25f)); g.drawRoundedRectangle(r,12,7);
    g.setColour(border); g.drawRoundedRectangle(r,12,2); }
  void paint(Graphics& g) override {
    const Colour blue(0xff1ea7ff), edge(0xff353f55);
    g.fillAll(Colour(0xff0d111a));
    box(g,{5,3,1662,100},edge); box(g,{8,110,1656,345},edge); box(g,{8,478,1454,354},edge); box(g,{1479,479,186,352},edge); box(g,{5,855,1662,83},edge);
    // cabecera
    g.setColour(Colour(0xffaebbd8)); g.fillRoundedRectangle(55,20,22,40,11); g.drawLine(66,62,66,83,5); g.drawLine(52,83,80,83,5);
    Path u; u.addCentredArc(66,45,21,21,0,1.57f,4.71f,true); g.strokePath(u,PathStrokeType(4));
    text(g,"Vocal Pro Mix",278,45,50,Colour(0xffc3cfe8),Font::bold|Font::italic);
    text(g,"Auto-Tune & FX Chain",245,82,24);
    box(g,{609,23,385,56},edge); text(g,"Preset:  "+presetName,800,51,23);
    // afinador
    text(g,"A",90,163,82,blue,Font::bold); text(g,"Auto-Tune",230,164,36,Colours::white,Font::bold);
    text(g,"Key",83,326,24); text(g,"Scale",92,389,24);
    g.setColour(edge); g.drawVerticalLine(349,112,453);
    static const char* names[]={"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
    float n=trace.back(); int m=roundToInt(n);
    text(g,n<0?String("-"):String(names[(m%12+12)%12]),553,272,68,blue,Font::bold);
    text(g,"Retune Speed",553,357,23); text(g,String(roundToInt(p.v("speed")))+" ms",553,392,23,Colours::white,Font::bold);
    text(g,"0",440,403,21); text(g,"100",666,403,21);
    // grafica
    box(g,{954,121,698,322},edge,Colour(0xff0c101a));
    static const float rows[]={151,189,229,269,308,346,383,419};
    static const char* lab[]={"C","B","A","G","F","E","D","C"};
    g.setColour(Colour(0x22ffffff));
    for (int i=0;i<8;++i) g.drawHorizontalLine((int)rows[i],1008,1642);
    for (int x=1008;x<1642;x+=59) g.drawVerticalLine(x,130,436);
    for (int i=0;i<8;++i) text(g,lab[i],976,(int)rows[i],23);
    static const float ys[]={419,401,383,364,346,308,289,269,249,229,209,189,151};
    Path curve; bool open=false;
    for (int i=0;i<(int)trace.size();++i) { float t=trace[(size_t)i]; if (t<0) { open=false; continue; }
      float pc=std::fmod(t,12.0f); int a=(int)pc; float y=ys[a]+(pc-a)*(ys[a+1]-ys[a]), x=1010+i*3.0f;
      if (open) curve.lineTo(x,y); else curve.startNewSubPath(x,y); open=true; }
    g.setColour(blue.withAlpha(0.3f)); g.strokePath(curve,PathStrokeType(11)); g.setColour(blue); g.strokePath(curve,PathStrokeType(4));
    // modulos
    const char* titles[]={"Compressor","EQ","De-Esser","Reverb","Delay"};
    const Colour cols[]={blue,Colour(0xff19e3a0),Colour(0xffb45cff),Colour(0xffff9d2e),Colour(0xff16c9b0)};
    const int mx[]={23,312,643,869,1183}, mw[]={247,295,186,278,254};
    for (int i=0;i<5;++i) {
      box(g,{(float)mx[i],495,(float)mw[i],324},cols[i],cols[i].withMultipliedBrightness(0.2f));
      text(g,titles[i],mx[i]+mw[i]/2+12,525,25,Colours::white,Font::bold);
      int ax=i<4?mx[i]+mw[i]+2:1440, end=i<4?mx[i+1]-2:1475;
      g.setColour(Colour(0xff4fd2ff)); g.drawArrow({(float)ax,620,(float)end,620},5,18,14);
    }
    // curva EQ (sigue las tres bandas)
    g.setColour(Colour(0xff0d1622)); g.fillRect(322,555,276,118);
    float l=620-p.v("low")*4, md=612-p.v("mid")*4, h=612-p.v("high")*4;
    Path e; e.startNewSubPath(322,655); e.quadraticTo(360,l,394,l); e.cubicTo(440,l,465,md,508,md); e.quadraticTo(535,md,555,h); e.quadraticTo(575,h,598,640);
    Path f(e); f.lineTo(598,673); f.lineTo(322,673); f.closeSubPath();
    g.setColour(blue.withAlpha(0.25f)); g.fillPath(f); g.setColour(blue); g.strokePath(e,PathStrokeType(3));
    for (auto pt : {Point<float>(394,l),Point<float>(508,md),Point<float>(555,h)}) g.fillEllipse(pt.x-7,pt.y-7,14,14);
    // sala de reverb
    g.setGradientFill(ColourGradient(Colour(0xffc89a62),1008,610,Colour(0xff1d130d),878,553,true)); g.fillRect(878,553,260,116);
    g.setColour(Colour(0x99301d10)); g.drawRect(975,585,66,52,2);
    for (auto c : {Point<int>(878,553),Point<int>(1138,553),Point<int>(878,669),Point<int>(1138,669)})
      g.drawLine((float)c.x,(float)c.y,c.x<1008?975.0f:1041.0f,c.y<600?585.0f:637.0f,2);
    g.setColour(Colour(0xffffe6b0)); for (int i=0;i<3;++i) { g.fillEllipse(930.0f+i*70,565,12,4); }
    // salida
    text(g,"Output",1561,506,28,Colours::white,Font::bold);
    float db=Decibels::gainToDecibels(meter,-60.0f);
    for (int i=0;i<24;++i) { bool lit=db>-60+i*2.5f; auto c=i>17?Colour(0xffffd21f):Colour(0xff35e53a);
      g.setColour(lit?c:c.withAlpha(0.12f)); g.fillRect(1629,753-i*9,9,6); g.fillRect(1641,753-i*9,9,6); }
    text(g,"Limiter",1538,801,21);
    // valores
    for (auto& k : ui) { if (!*k.label) continue;
      String id(k.id), val; float v=p.v(k.id);
      if (id=="time") val=StringArray{"1/4","1/8","1/16"}[(int)v];
      else if (id=="ratio") val=String(v,0)+":1";
      else if (id=="decay") val=String(v,1)+" s";
      else if (id=="att"||id=="rel"||id=="pre") val=String(roundToInt(v))+" ms";
      else if (id=="flex"||id=="human"||id.endsWith("mix")||id=="fb") val=String(roundToInt(v))+" %";
      else if (id=="dred") val="-"+String(roundToInt(v))+" dB";
      else val=(v>0&&id!="cth"?"+":"")+String(v,1)+" dB";
      int y=k.y+k.r+(k.r>50?20:14);
      text(g,k.label,k.x,y,21); text(g,val,k.x,y+25,21,Colours::white); }
    // pie
    Path w; w.startNewSubPath(68,897); for (int i=1;i<=8;++i) w.lineTo(68+i*7.0f,897+(i==3?-18.0f:i==4?16.0f:i==5?-9.0f:0.0f));
    g.setColour(Colour(0xffaebbd8)); g.strokePath(w,PathStrokeType(4));
    text(g,"Vocal Pro Mix",248,897,34,Colour(0xffc3cfe8),Font::bold|Font::italic);
    text(g,CharPointer_UTF8("Tu Voz, En Su Mejor Versi\xc3\xb3n"),835,900,26,Colour(0xffaebbd8),Font::italic);
    g.setColour(edge); g.drawHorizontalLine(900,418,650); g.drawHorizontalLine(900,1022,1275);
    box(g,{1369,873,235,50},blue.darker()); text(g,"Studio Quality",1506,898,23,blue,Font::bold);
    g.setColour(blue); g.drawEllipse(1391,885,27,27,3); g.drawLine(1397,898,1403,905,3); g.drawLine(1403,905,1413,892,3);
  }
};

struct Editor : AudioProcessorEditor {
  Canvas canvas;
  Editor(Proc& p) : AudioProcessorEditor(p), canvas(p) {
    addAndMakeVisible(canvas); setResizable(true,true); setResizeLimits(836,471,1672,941);
    getConstrainer()->setFixedAspectRatio(1672.0/941.0); setSize(1170,659);
  }
  void resized() override { canvas.setTransform(AffineTransform::scale(getWidth()/1672.0f)); }
};
AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }

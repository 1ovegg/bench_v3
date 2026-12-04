const BENCH_TEXT=[
 '清晨，我推开窗户，发现昨夜的雨已经停了。',
 '街边的树叶还挂着水珠，阳光慢慢照进安静的房间。',
 '我给自己倒了一杯温水，准备开始今天的工作。',
 '桌上的笔记本里，记着昨天没有完成的几个想法。',
 '我决定先把最重要的一件事做好，再处理其他安排。',
 '等到傍晚忙完以后，就去附近的公园散散步。'
];
const BENCH_CASES=[
 {id:'baseline',name:'基准：全程同音色',change:{},speaker_change:false},
 {id:'voice_female',name:'单句换女声音色',change:{voice:'longanhuan_v3.1'},speaker_change:true},
 {id:'voice_male',name:'单句换男声音色',change:{voice:'xunanchuan_v3.1'},speaker_change:true,optional:true},
 {id:'rate_fast',name:'同音色 · 单句语速 1.4×',change:{rate:1.4},speaker_change:false},
 {id:'rate_slow',name:'同音色 · 单句语速 0.7×',change:{rate:.7},speaker_change:false},
 {id:'pitch',name:'同音色 · 单句音调 1.25×',change:{pitch:1.25},speaker_change:false},
 {id:'volume',name:'同音色 · 单句音量 80',change:{volume:80},speaker_change:false},
 {id:'emotion',name:'同音色 · 单句兴奋',change:{tag:'[excited]'},speaker_change:false},
 {id:'whisper',name:'同音色 · 单句耳语',change:{tag:'[whispers]'},speaker_change:false,optional:true},
 {id:'continuous',name:'补充：整段一次生成，同音色',change:{},speaker_change:false,continuous:true}
];
function parseWav(buffer){
 const bytes=new Uint8Array(buffer),v=new DataView(buffer);const str=(p,n)=>String.fromCharCode(...bytes.subarray(p,p+n));
 if(bytes.length<12||str(0,4)!=='RIFF'||str(8,4)!=='WAVE')throw Error('模型未返回标准 WAV 音频，请检查格式。');
 let fmt,data;for(let p=12;p+8<=bytes.length;){let n=v.getUint32(p+4,true),end=p+8+n;
  // Qwen WAV uses large RIFF/data placeholders (e.g. 0x7fffff9b).
  // Accept only a streaming data-size marker, not an ordinarily truncated chunk.
  if(end>bytes.length){if(str(p,4)==='data'&&n>=0x7fff0000&&v.getUint32(4,true)>=0x7fff0000){n=bytes.length-p-8;end=bytes.length}else throw Error('WAV 数据不完整')}
  if(str(p,4)==='fmt ')fmt=bytes.slice(p+8,end);if(str(p,4)==='data')data=bytes.slice(p+8,end);p=end+(n%2)}
 if(!fmt||fmt.length<16||!data)throw Error('WAV 缺少格式或音频数据');
 const f=new DataView(fmt.buffer),format=f.getUint16(0,true),channels=f.getUint16(2,true),sampleRate=f.getUint32(4,true),blockAlign=f.getUint16(12,true);
 if(![1,3,65534].includes(format)||!blockAlign||!sampleRate||!channels||data.length%blockAlign)throw Error('不支持此 WAV 编码，无法无损拼接');
 if(format===65534&&(fmt.length<40||![1,3].includes(f.getUint16(24,true))))throw Error('不支持此 WAV 扩展编码');
 return{fmt,data,sampleRate,channels,blockAlign,duration:data.length/blockAlign/sampleRate};
}
function makeWav(fmt,data){
 const pad=fmt.length%2,out=new Uint8Array(12+8+fmt.length+pad+8+data.length+(data.length%2)),v=new DataView(out.buffer);const put=(p,s)=>{for(let i=0;i<s.length;i++)out[p+i]=s.charCodeAt(i)};
 put(0,'RIFF');v.setUint32(4,out.length-8,true);put(8,'WAVE');put(12,'fmt ');v.setUint32(16,fmt.length,true);out.set(fmt,20);const p=20+fmt.length+pad;put(p,'data');v.setUint32(p+4,data.length,true);out.set(data,p+8);return new Blob([out],{type:'audio/wav'});
}
function joinWavs(parts,gapMs=250){
 if(!parts.length)throw Error('没有可拼接的句子');const first=parts[0];
 for(const p of parts)if(p.fmt.length!==first.fmt.length||p.fmt.some((x,i)=>x!==first.fmt[i]))throw Error('各句音频格式不一致，已停止拼接');
 const gapFrames=Math.round(first.sampleRate*gapMs/1000),gapBytes=gapFrames*first.blockAlign,total=parts.reduce((n,p)=>n+p.data.length,0)+gapBytes*(parts.length-1),out=new Uint8Array(total);let offset=0;const ranges=[];
 // 8-bit PCM silence is unsigned mid-point, all other supported encodings use zero.
 const f=new DataView(first.fmt.buffer);if(f.getUint16(14,true)===8)out.fill(128);
 for(let i=0;i<parts.length;i++){const p=parts[i],start=offset/first.blockAlign/first.sampleRate;out.set(p.data,offset);offset+=p.data.length;ranges.push({sentence_index:i+1,start_s:start,end_s:offset/first.blockAlign/first.sampleRate});if(i<parts.length-1)offset+=gapBytes}
 return{blob:makeWav(first.fmt,out),ranges,duration:total/first.blockAlign/first.sampleRate,sample_rate:first.sampleRate};
}
function crc32(bytes){let c=0xffffffff;for(const b of bytes){c^=b;for(let i=0;i<8;i++)c=(c>>>1)^((c&1)?0xedb88320:0)}return(c^0xffffffff)>>>0}
async function zipFiles(files){
 const enc=new TextEncoder(),local=[],central=[];let offset=0,centralSize=0;
 for(const file of files){const name=enc.encode(file.name),data=new Uint8Array(await file.blob.arrayBuffer()),crc=crc32(data),h=new Uint8Array(30+name.length),v=new DataView(h.buffer);v.setUint32(0,0x04034b50,true);v.setUint16(4,20,true);v.setUint16(6,0x800,true);v.setUint32(14,crc,true);v.setUint32(18,data.length,true);v.setUint32(22,data.length,true);v.setUint16(26,name.length,true);h.set(name,30);local.push(h,data);
 const ch=new Uint8Array(46+name.length),cv=new DataView(ch.buffer);cv.setUint32(0,0x02014b50,true);cv.setUint16(4,20,true);cv.setUint16(6,20,true);cv.setUint16(8,0x800,true);cv.setUint32(16,crc,true);cv.setUint32(20,data.length,true);cv.setUint32(24,data.length,true);cv.setUint16(28,name.length,true);cv.setUint32(42,offset,true);ch.set(name,46);central.push(ch);centralSize+=ch.length;offset+=h.length+data.length;
 }
 const end=new Uint8Array(22),ev=new DataView(end.buffer);ev.setUint32(0,0x06054b50,true);ev.setUint16(8,files.length,true);ev.setUint16(10,files.length,true);ev.setUint32(12,centralSize,true);ev.setUint32(16,offset,true);return new Blob([...local,...central,end],{type:'application/zip'});
}

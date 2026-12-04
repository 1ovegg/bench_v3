const voices=['longanlingxin_v3.1','xunanchuan_v3.1','longanhuan_v3.1','longanfengyue_v3.1'];
const json=(error,status=400)=>Response.json({error},{status,headers:{'Cache-Control':'no-store'}});
export async function synthesize(request,env={},fetcher=fetch){
 if(request.method!=='POST')return json('仅支持 POST',405);
 if(request.headers.get('origin') && request.headers.get('origin')!==new URL(request.url).origin)return json('请求来源不匹配',403);
 try{
 const raw=await request.text();if(raw.length>100000)return json('请求过大',413);let body;try{body=JSON.parse(raw)}catch{return json('请求必须为 JSON')}
 if(!body||typeof body!=='object')return json('请求格式不正确');
 const key=typeof body.apiKey==='string'&&body.apiKey.trim()||env.DASHSCOPE_API_KEY;
 if(!key)return json('请输入所选地域的 API Key，或配置服务端 DASHSCOPE_API_KEY。');
 if(typeof key!=='string'||/[\r\n]/.test(key))return json('API Key 格式不正确');
 if(typeof body.text!=='string'||!body.text.trim())return json('合成文本不能为空');
 if(body.text.length>20000)return json('本工具单次最多接受 20000 字符，请分段合成。');
 if(!['cn-beijing','ap-southeast-1'].includes(body.region))return json('不支持的地域');
 if(!voices.includes(body.voice))return json('请选择本模型支持的音色');
 if(!['mp3','wav'].includes(body.format))return json('不支持的格式');
 const input={text:body.text,voice:body.voice,format:body.format,enable_ssml:body.enable_ssml===true};
 for(const [name,min,max]of [['rate',.5,2],['pitch',.5,2],['volume',0,100],['seed',0,65535]]){const v=body[name];if(typeof v!=='number'||!Number.isFinite(v)||v<min||v>max||(['volume','seed'].includes(name)&&!Number.isInteger(v)))return json(name+' 参数超出范围');input[name]=v}
 if(![24000,44100,48000].includes(body.sample_rate))return json('不支持的采样率');input.sample_rate=body.sample_rate;
 if(body.instruction){if(typeof body.instruction!=='string'||body.instruction.length>2000)return json('风格指令过长');input.instruction=body.instruction}
 const signal=AbortSignal.timeout(180000);
 const response=await fetcher('https://'+body.region+'.maas.qwencloudapi.com/api/v1/services/audio/tts/SpeechSynthesizer',{method:'POST',headers:{Authorization:'Bearer '+key,'Content-Type':'application/json'},body:JSON.stringify({model:'qwen-audio-3.1-tts-plus',input}),signal});
 let data;try{data=await response.json()}catch{return json('上游返回了非 JSON 响应，请稍后重试。',502)}
 if(!response.ok||data.code){const message=String(data.message||data.code||'上游请求失败').split(key).join('[redacted]').slice(0,1000);return json('Qwen API：'+message+(data.request_id?'（请求 ID：'+data.request_id+'）':''),response.status===401?401:502)}
 const url=data.output?.audio?.url;if(!url)return json('上游未返回音频地址',502);
 const u=new URL(url);
 // Model Studio may return HTTP OSS result URLs; download those over HTTPS.
 if(u.protocol==='http:'&&!u.port&&/\.oss[-.][a-z0-9-]+\.aliyuncs\.com$/i.test(u.hostname))u.protocol='https:';
 if(u.protocol!=='https:'||u.username||u.password||/^(localhost|127\.|10\.|192\.168\.|169\.254\.|\[)/i.test(u.hostname))return json('上游音频地址无效',502);
 const audio=await fetcher(u.href,{signal});if(!audio.ok)return json('音频已生成，但下载失败，请重试。',502);
 return new Response(audio.body,{headers:{'Content-Type':body.format==='wav'?'audio/wav':'audio/mpeg','Content-Disposition':'attachment; filename="qwen-speech.'+body.format+'"','Cache-Control':'no-store','X-Content-Type-Options':'nosniff','X-Audio-Format':body.format}});
 }catch(e){return json(e.name==='TimeoutError'?'模型请求超时，请缩短文本后重试。':'连接模型服务失败，请检查网络后重试。',502)}
}

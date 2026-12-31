"""Conservative local fallback for the immutable public model reader.

Never repeat a range within the same layer. Use disk during a network
cooldown. Refusals, protocol errors and bad data disable remote reads for
the remainder of this run. Only ordinary read interruptions may recover.
"""
import threading
import time


class ReadBudget:
    def __init__(self, clock=time.monotonic):
        self.clock=clock
        self.lock=threading.Lock()
        self.until=0.
        self.failed=0
        self.events=[]
        self.pooled=False
        self.local=threading.local()
        self.sessions=[]
        self.closed=False

    def _reader(self,requests):
        if not self.pooled:
            return requests.get
        # A worker owns its HTTP pool. No URL, cookie or credentials are
        # carried by our code from one independent range to the next.
        session=getattr(self.local,'session',None)
        if session is None:
            with self.lock:
                if self.closed:
                    raise RuntimeError('closed reader')
                session=requests.Session()
                self.sessions.append(session)
                self.local.session=session
        session.cookies.clear()
        return session.get

    def close(self):
        # Called only after all network workers have joined.
        with self.lock:
            self.closed=True
            sessions,self.sessions=self.sessions,[]
        for session in sessions:
            session.close()

    def disabled(self):
        with self.lock:
            return self.closed or self.clock() < self.until

    def fault(self,layer,reason):
        with self.lock:
            transient=reason in {'timeout','interrupted','no_progress','short_range'}
            t=self.clock()
            if t>=self.until:
                self.failed+=1
            wait=180 if transient and self.failed<2 else None
            self.until=max(self.until,t+wait if wait else float('inf'))
            self.events.append(dict(layer=layer,cause=reason,cooldown_s=wait))

    def read(self,url,n,region,layer):
        import requests
        if self.disabled():
            return False
        off,data=region
        end=off+len(data)-1
        begin=self.clock()
        try:
            with self._reader(requests)(url,headers={'Range':f'bytes={off}-{end}',
                                           'Accept-Encoding':'identity'},
                              stream=True,timeout=(6,12)) as response:
                if response.status_code!=206:
                    self.fault(layer,'http_'+str(response.status_code))
                    return False
                if response.headers.get('Content-Range')!=f'bytes {off}-{end}/{n}':
                    self.fault(layer,'content_range')
                    return False
                while data:
                    count=response.raw.readinto(data[:1<<20])
                    if not count:
                        self.fault(layer,'short_range')
                        return False
                    if self.clock()-begin>50.:
                        self.fault(layer,'no_progress')
                        return False
                    data=data[count:]
            return True
        except Exception as exc:
            kind=type(exc).__name__
            if kind in {'ReadTimeout','ReadTimeoutError','Timeout','TimeoutError','ConnectTimeout'}:
                reason='timeout'
            elif kind in {'ConnectionResetError','ChunkedEncodingError','ProtocolError','IncompleteRead'}:
                reason='interrupted'
            else:
                reason='reader_error'
            self.fault(layer,reason)
            return False

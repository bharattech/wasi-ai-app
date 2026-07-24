# steps for deploying wasi3-ai-app

   $  kubectl delete workloaddeployment wasi3-ai-app
   $  kubectl delete service wasi3-ai-app
   $  k3d cluster delete wasmcloud

   $ k3d cluster create wasmcloud --port "80:30950@server:0"

   $ helm install wasmcloud --version 2.5.2 oci://ghcr.io/wasmcloud/charts/runtime-operator \
     --namespace wasmcloud --create-namespace \
     -f /home/b/me/WebAssembly/wasmCloud/p3/wasip3-ai-app/deployment/values.local.yaml
   
   $ kubectl get pods -l app.kubernetes.io/instance=wasmcloud -n wasmcloud
   
   $ kubectl rollout status deploy -l app.kubernetes.io/instance=wasmcloud -n wasmcloud
   
   $ kubectl apply -f /home/b/me/WebAssembly/wasmCloud/p3/wasip3-ai-app/deployment/deployment.yaml
   
   $ kubectl get workloaddeployments

   $ kubectl get endpoints wasi3-ai-app -n wasmcloud
   Warning: v1 Endpoints is deprecated in v1.33+; use discovery.k8s.io/v1 EndpointSlice
   NAME        ENDPOINTS       AGE
   wasi3-ai-app   10.42.0.42:80   19s

   $ curl -v localhost
   
   $ kubectl logs -n wasmcloud hostgroup-default-5d4f7ff59-5bt7m

   $ kubectl describe pod -n wasmcloud hostgroup-default-7596596c59-px56t | grep -A5 "Args:"
   $ kubectl get hosts -n wasmcloud
   
   $ kubectl describe host -n wasmcloud materialistic-achieve-5365

   ---make required data/model files into /mnt/data from /testdata

   $ kubectl apply -f /home/b/me/WebAssembly/wasmCloud/p3/wasip3-ai-app/deployment/temp-copier.yaml

   $ kubectl cp /home/b/me/WebAssembly/wasmCloud/p3/wasip3-ai-app/testdata/. wasmcloud/temp-copier:/mnt/data/

   $ kubectl exec -it -n wasmcloud hostgroup-default-7596596c59-px56t -- ls -la /var/data

   $ kubectl exec -it -n wasmcloud temp-copier -- ls -la /mnt/data

   $ kubectl delete pod temp-copier -n wasmcloud

   //$ kubectl exec -it -n wasmcloud temp-copier -- sh -c 'mv /mnt/data/testdata/* /mnt/data/ && rmdir /mnt/data/testdata'

   ---
   
   $ kubectl get pod -n wasmcloud hostgroup-default-7596596c59-px56t -o jsonpath='{.spec.containers[0].image}'

  $ docker login ghcr.io -u bharattech
  $ wash oci push ghcr.io/bharattech/wasi3-ai-app-web:0.1.0 ./target/wasm32-wasip2/release/web.wasm
  $ wash oci push ghcr.io/bharattech/wasi3-ai-app-backend:0.1.0 ./target/wasm32-wasip2/release/backend.wasm
  $ wash oci push ghcr.io/bharattech/wasi3-ai-app-summarizer:0.1.0 ./target/wasm32-wasip2/release/summarizer.wasm

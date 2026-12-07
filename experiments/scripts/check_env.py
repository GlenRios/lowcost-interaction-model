import torch

print("torch:", torch.__version__)
print("cuda disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("arquitecturas:", torch.cuda.get_arch_list())
    x = torch.randn(1000, 1000, device="cuda")
    print("prueba en GPU ok:", float((x @ x).sum()) != 0.0)

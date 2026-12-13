import torch
from torchvision import datasets, transforms


def get_mnist_datasets(data_dir="./data", download=True):
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(
        root=data_dir, train=True, download=download, transform=transform
    )
    test_data = datasets.MNIST(
        root=data_dir, train=False, download=download, transform=transform
    )
    return train_data, test_data


if __name__ == "__main__":
    train_ds, test_ds = get_mnist_datasets()
    image, label = train_ds[0]
    print(f"Training images: {len(train_ds)}")
    print(f"Testing images:  {len(test_ds)}")
    print(f"One image shape: {tuple(image.shape)}")
    print(f"First image label: {label}")

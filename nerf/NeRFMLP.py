import torch.nn as nn
import torch

class NeRFMLP(nn.Module):
    def __init__(self, input_dim = 63, 
                 num_hidden_layer_nodes=256, 
                 encoded_view_direction_dim=27,
                 num_hidden_layers = 8,
                 skip_layer=5):
        super().__init__()
        self.skip_layer = skip_layer 
        self.hidden_layers = nn.ModuleList()
        for i in range(num_hidden_layers):
            if(i == 0):
                self.hidden_layers.append(nn.Linear(input_dim, num_hidden_layer_nodes))
            elif(i == skip_layer):
                self.hidden_layers.append(nn.Linear(input_dim+num_hidden_layer_nodes, num_hidden_layer_nodes)) # 256 from layer 5 + 63 from original input
            else:
                self.hidden_layers.append(nn.Linear(num_hidden_layer_nodes, num_hidden_layer_nodes))

        self.density_layer = nn.Linear(num_hidden_layer_nodes, 1)
        self.feature_layer = nn.Linear(num_hidden_layer_nodes, num_hidden_layer_nodes) #  feature_layer turns the output of layer 8 into the feature vector, description of the point (material)
        self.color_hidden_layer = nn.Linear(num_hidden_layer_nodes + encoded_view_direction_dim, num_hidden_layer_nodes // 2) # 256 + 27 = 283 -> 128  mixes the description with the encoded view direction
        self.rgb_layer = nn.Linear(num_hidden_layer_nodes // 2, 3)

    def forward(self, encoded_points, encoded_view_directions):
        """forward: runs encoded coordinates through 8 layers (with skip layer 6) to get density, 
        then joins the feature with encoded view directions to get the RGB color"""
        h = encoded_points
        for i in range(len(self.hidden_layers)):
            if i == self.skip_layer: # if 6th layer (index 5)
                h = torch.cat([h, encoded_points], dim=-1)
            h = torch.relu(self.hidden_layers[i](h)) # take layer number i, give it the h as input, then send it to relu
        density = torch.relu(self.density_layer(h)) # h -> density_layer -> relu -> density
        feature = self.feature_layer(h) # h -> feature_layer -> feature
        h = torch.cat([feature, encoded_view_directions], dim=-1)
        h = torch.relu(self.color_hidden_layer(h))
        rgb = torch.sigmoid(self.rgb_layer(h))
        
        return rgb, density


if __name__ == "__main__":
    model = NeRFMLP()
    points = torch.rand(4, 63)      # tensor of shape 4,63 with randoms 0 to 1, so it is making 4 vectors of 63 numbers
                                    #  point x y z -> positionalEncoder 10 -> 63 numbers
    directions = torch.rand(4, 27)  # for view directions
    rgb, density = model(points, directions)
    print("rgb:", rgb.shape)        # expect torch.Size([4, 3]) 4 points 3 rgb value each
    print("density:", density.shape)    # expect torch.Size([4, 1]) 
    print("rgb value min: ", rgb.min().item())
    print("rgb value max: ", rgb.max().item())
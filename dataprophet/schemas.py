from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):

    genre_bota: str = Field(min_length=1)
    espece: str = Field(min_length=1)
    stadededeveloppement: str = Field(min_length=1)
    hauteurarbre: str = Field(min_length=1)
    typenature: str = Field(min_length=1)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class PredictionResponse(BaseModel):

    prediction: float
    label: str


class Feedback(BaseModel):

    features: CustomerFeatures
    label_correct: float = Field(ge=0)
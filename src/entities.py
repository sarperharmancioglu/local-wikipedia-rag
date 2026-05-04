"""Entity registry for ingestion and query routing.

Each entity explicitly stores:
- name
- type ("person" or "place")
- wikipedia_title
"""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Entity:
    """Represents one Wikipedia entity to ingest."""

    entity_id: str
    name: str
    type: str  # person | place
    wikipedia_title: str
    aliases: list[str]

    @property
    def entity_type(self) -> str:
        """Compatibility alias used by other modules."""
        return self.type

    @property
    def wiki_title(self) -> str:
        """Compatibility alias used by other modules."""
        return self.wikipedia_title


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _entity(name: str, entity_type: str, wikipedia_title: str, aliases: list[str]) -> Entity:
    return Entity(
        entity_id=f"{entity_type}_{_slug(name)}",
        name=name,
        type=entity_type,
        wikipedia_title=wikipedia_title,
        aliases=aliases,
    )


PEOPLE = [
    _entity("Albert Einstein", "person", "Albert_Einstein", ["einstein"]),
    _entity("Marie Curie", "person", "Marie_Curie", ["curie"]),
    _entity("Leonardo da Vinci", "person", "Leonardo_da_Vinci", ["da vinci"]),
    _entity("William Shakespeare", "person", "William_Shakespeare", ["shakespeare"]),
    _entity("Ada Lovelace", "person", "Ada_Lovelace", ["lovelace"]),
    _entity("Nikola Tesla", "person", "Nikola_Tesla", ["tesla"]),
    _entity("Lionel Messi", "person", "Lionel_Messi", ["messi"]),
    _entity("Cristiano Ronaldo", "person", "Cristiano_Ronaldo", ["ronaldo", "cr7"]),
    _entity("Taylor Swift", "person", "Taylor_Swift", ["swift"]),
    _entity("Frida Kahlo", "person", "Frida_Kahlo", ["kahlo"]),
    _entity("Isaac Newton", "person", "Isaac_Newton", ["newton"]),
    _entity("Mahatma Gandhi", "person", "Mahatma_Gandhi", ["gandhi"]),
    _entity("Steve Jobs", "person", "Steve_Jobs", ["jobs"]),
    _entity("Wolfgang Amadeus Mozart", "person", "Wolfgang_Amadeus_Mozart", ["mozart"]),
    _entity("Cleopatra", "person", "Cleopatra", ["cleopatra vii"]),
    _entity("Charles Darwin", "person", "Charles_Darwin", ["darwin"]),
    _entity("Pablo Picasso", "person", "Pablo_Picasso", ["picasso"]),
    _entity("Stephen Hawking", "person", "Stephen_Hawking", ["hawking"]),
    _entity("Serena Williams", "person", "Serena_Williams", ["serena"]),
    _entity("Beyonce", "person", "Beyonce", ["beyonce", "beyonce knowles"]),
]

PLACES = [
    _entity("Eiffel Tower", "place", "Eiffel_Tower", ["eiffel"]),
    _entity("Great Wall of China", "place", "Great_Wall_of_China", ["great wall"]),
    _entity("Taj Mahal", "place", "Taj_Mahal", ["taj"]),
    _entity("Grand Canyon", "place", "Grand_Canyon", ["canyon"]),
    _entity("Machu Picchu", "place", "Machu_Picchu", ["machu"]),
    _entity("Colosseum", "place", "Colosseum", ["coliseum"]),
    _entity("Hagia Sophia", "place", "Hagia_Sophia", ["ayasofya"]),
    _entity("Statue of Liberty", "place", "Statue_of_Liberty", ["liberty statue"]),
    _entity("Pyramids of Giza", "place", "Giza_pyramid_complex", ["giza pyramids", "pyramids"]),
    _entity("Mount Everest", "place", "Mount_Everest", ["everest"]),
    _entity("Stonehenge", "place", "Stonehenge", []),
    _entity("Petra", "place", "Petra", ["petra jordan"]),
    _entity("Christ the Redeemer", "place", "Christ_the_Redeemer_(statue)", ["redeemer"]),
    _entity("Niagara Falls", "place", "Niagara_Falls", ["niagara"]),
    _entity("Mount Fuji", "place", "Mount_Fuji", ["fuji"]),
    _entity("Sydney Opera House", "place", "Sydney_Opera_House", ["sydney opera"]),
    _entity("Acropolis of Athens", "place", "Acropolis_of_Athens", ["acropolis"]),
    _entity("Angkor Wat", "place", "Angkor_Wat", ["angkor"]),
    _entity("Burj Khalifa", "place", "Burj_Khalifa", ["burj"]),
    _entity("Sahara Desert", "place", "Sahara", ["sahara"]),
]

ALL_ENTITIES = PEOPLE + PLACES

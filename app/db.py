"""User storage: a small SQLite database read through SQLAlchemy.

Only bcrypt hashes are stored, never passwords. The database file (users.db) is
created on first use and is git-ignored. When the users table is empty, the three
demo users are added, so the project works right after cloning.

Run from the project root to create the database and list its users:
    python -m app.db
"""
import os
from typing import Optional

from sqlalchemy import Integer, String, create_engine, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

DB_URL = os.getenv("USERS_DB_URL", "sqlite:///./users.db")
engine = create_engine(DB_URL)

ROLES = ("employee", "manager", "hr")

# Demo accounts for the synthetic company (bcrypt hashes; demo passwords are in the README).
# Fictional people. (username, first name, last name, role, password hash)
DEMO_USERS = [
    ("emp1", "Ananya", "Rao", "employee", "$2b$12$dxEBTbA9NKyuei2A7rCvr..OJ9doIUNZBrdVNURItqjgg73Sr0tne"),
    ("mgr1", "Vikram", "Mehta", "manager", "$2b$12$qEmOpxtOeo9c3R1jqAkTW.bXeS6swhs9m6STVC9eH0wbrYh65kcYa"),
    ("hr1", "Priya", "Nair", "hr", "$2b$12$xKNHJ/YqlvfkS2pRiqn./OgeA5/Ks7RPmhGgiaHXrhymHgM3HJ0ta"),
]


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, index=True)  # login ID
    first_name: Mapped[str] = mapped_column(String(50))      # two people may share a name
    last_name: Mapped[str] = mapped_column(String(50), default="")  # may be empty
    password_hash: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(20))


def init_db() -> None:
    """Create the users table if needed, and add the demo users if it is empty."""
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        if session.scalar(select(func.count()).select_from(User)) == 0:
            session.add_all(
                User(username=u, first_name=f, last_name=l, role=r, password_hash=h)
                for u, f, l, r, h in DEMO_USERS
            )
            session.commit()


def get_user(username: str) -> Optional[User]:
    """The user with this username, or None."""
    with Session(engine) as session:
        return session.scalar(select(User).where(User.username == username))


def create_user(username: str, first_name: str, last_name: str, password_hash: str,
                role: str) -> Optional[User]:
    """Save a new user and return it, or return None if the username is already taken."""
    with Session(engine) as session:
        user = User(username=username, first_name=first_name, last_name=last_name,
                    password_hash=password_hash, role=role)
        session.add(user)
        try:
            session.commit()
        except IntegrityError:           # the unique rule on username was broken
            session.rollback()
            return None
        session.refresh(user)            # load the id the database gave it
        return user


if __name__ == "__main__":
    init_db()
    with Session(engine) as session:
        users = session.scalars(select(User).order_by(User.id)).all()
    print(f"Database: {DB_URL}")
    print(f"{len(users)} users")
    for u in users:
        print(f"  {u.id}  {u.username:10} {u.first_name + ' ' + u.last_name:18} {u.role}")

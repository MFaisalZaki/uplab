(define (domain reuse)
  (:requirements :strips :typing)
  (:types location)
  (:predicates (at ?l - location) (move ?a - location ?b - location))
  (:action move
    :parameters (?from - location ?to - location)
    :precondition (and (at ?from) (move ?from ?to))
    :effect (and (not (at ?from)) (at ?to))))

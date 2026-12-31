import Fourier.StaircaseExchangeScript

/-!
# Opposite signs in every strict merge

The comparison is strict. A slot from the earlier side is never a
member of the low bin at such a meeting, and a slot from the later
side is never a member of the high bin. Equality is processed only
by the separate tie schedule.
-/

namespace Fourier.Staircase.Exchange
open Secondary Contents

def ordinaryRule : Rule := fun _ d => d
def clamp (v z : ℕ) : Rule := fun i d =>
  if z ≤ Reading.V v i then false else if z ≤ Reading.H i then true else d

def Regular (f : Rule) (bs : List Bin) : Prop :=
  (∀ b ∈ bs, ∀ i ∈ b.bands, f i false = b.left ∧ f i true = b.right) ∧
  bs.Pairwise (fun a b => a.left = false ∧ b.right = true)

variable {f : Rule} {p : Profile} {bs : List Bin} {x y : Side}

theorem secondary_regular (s : ℕ) : Regular ordinaryRule (secondary s) := by
  constructor
  · intro b hb
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hb
    exact fun _ _ => ⟨rfl,rfl⟩
  · simp [secondary,List.pairwise_map,middle]
    exact List.pairwise_lt_range.imp (fun _ => trivial)

theorem primary_regular (v z s : ℕ) : Regular (clamp v z) (primary v z s) := by
  constructor
  · intro b hb i hi
    rcases List.mem_append.mp hb with first|last
    · rcases List.mem_cons.mp first with rfl|mid
      · have h := of_decide_eq_true (List.mem_filter.mp hi).2
        simp [clamp,h,low]
      · obtain ⟨a,ha,rfl⟩ := List.mem_map.mp mid
        have eq : i = a := List.mem_singleton.mp hi
        subst a
        have lo := of_decide_eq_true (List.mem_filter.mp (List.mem_filter.mp ha).1).2
        have top := of_decide_eq_true (List.mem_filter.mp ha).2
        simp [clamp,lo,top,middle]
    · obtain rfl := List.mem_singleton.mp last
      have lo := of_decide_eq_true (List.mem_filter.mp (List.mem_filter.mp hi).1).2
      have top := of_decide_eq_true (List.mem_filter.mp hi).2
      simp [clamp,lo,top,high]
  · simp [primary,List.pairwise_append,List.pairwise_map,middle,low,high]
    constructor
    · rintro _ (⟨_,_,rfl⟩|rfl) <;> rfl
    · have all (l : List ℕ) : l.Pairwise (fun _ _ => True) := by
        induction l <;> simp_all
      exact all _

theorem Regular.tail {b : Bin} (h : Regular f (b::bs)) : Regular f bs :=
  ⟨fun c hc => h.1 c (List.mem_cons_of_mem _ hc),(List.pairwise_cons.mp h.2).2⟩

def ReadySide (f : Rule) (p : Profile) (bs : List Bin) (x : Side) (d : Bool) :=
  ∀ b ∈ bs, ∀ i ∈ x b, direction f p i = if d then b.right else b.left

def Uniform (p : Profile) (side : Bool) (cs : List ℕ) (d : Bool) :=
  ∀ c ∈ cs, p (side,c) = d

theorem Uniform.ready {side d : Bool} {cs : List ℕ} (h : Uniform p side cs d)
    (reg : Regular f bs) :
    ReadySide f p bs (groups side cs) d := by
  intro b hb i hi
  obtain ⟨e,chunk,band⟩ := rows_slots hi
  rw [direction,owner,e,h _ chunk]
  cases d
  · exact (reg.1 b hb _ band).1
  · exact (reg.1 b hb _ band).2

theorem ReadySide.tail {b : Bin} {d : Bool} (h : ReadySide f p (b::bs) x d) :
    ReadySide f p bs x d := fun c hc => h c (List.mem_cons_of_mem _ hc)

theorem merge_agrees (reg : Regular f bs)
    (left : ReadySide f p bs x true) (right : ReadySide f p bs y false) :
    ∀ t ∈ merge x y bs, Agrees f p t := by
  induction bs with
  | nil => simp [merge]
  | cons b bs ih =>
    intro t ht
    rcases List.mem_append.mp ht with first|later
    · rw [strict] at first
      split at first
      · contradiction
      next ne =>
        obtain rfl := List.mem_singleton.mp first
        have ord := (List.pairwise_cons.mp reg.2).1
        have any := not_or.mp ne
        obtain ⟨i,hi⟩ := List.exists_mem_of_ne_nil _ any.1
        obtain ⟨c,hc,_⟩ := List.mem_flatMap.mp hi
        constructor
        · intro a ha
          obtain ⟨e,he,mem⟩ := List.mem_flatMap.mp ha
          exact (left e (List.mem_cons_of_mem _ he) a mem).trans (ord e he).2
        · intro a ha
          exact (right b List.mem_cons_self a ha).trans (ord c hc).1
    · obtain ⟨u,hu,rfl⟩ := List.mem_map.mp later
      exact ih reg.tail left.tail right.tail u hu

theorem ties_agree (left : ReadySide f p bs x false) (right : ReadySide f p bs y true) :
    ∀ t ∈ ties x y bs, Agrees f p t := by
  induction bs with
  | nil => simp [ties]
  | cons b bs ih =>
    intro t ht
    rcases List.mem_cons.mp ht with rfl|later
    · exact ⟨left b List.mem_cons_self,right b List.mem_cons_self⟩
    · obtain ⟨u,hu,rfl⟩ := List.mem_map.mp later
      exact ih left.tail right.tail u hu

theorem flipped_agree {js : List Job} (h : ∀ t ∈ js, Agrees f p t) :
    ∀ t ∈ back js, Agrees f p t := by
  intro t ht
  obtain ⟨u,hu,rfl⟩ := List.mem_map.mp ht
  exact (h u (List.mem_reverse.mp hu)).symm

end Fourier.Staircase.Exchange
